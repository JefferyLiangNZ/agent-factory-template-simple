from bedrock_agentcore import BedrockAgentCoreApp
from strands import Agent
import boto3
import os
from datetime import datetime
import uuid
import json

app = BedrockAgentCoreApp(debug=True)

# Configuration placeholders (replaced during deployment)
QUEUE_URL = "QUEUE_URL_VALUE"
TENANT_ID = "TENANT_ID_VALUE"
AGENT_RUNTIME_ID = "AGENT_RUNTIME_ID_VALUE"
MODEL_ID = "MODEL_ID_VALUE"
SYSTEM_PROMPT = """SYSTEM_PROMPT_VALUE"""

# Initialize AWS clients
region = os.environ.get("AWS_REGION", "us-west-2")
sqs = boto3.client("sqs", region_name=region)
dynamodb = boto3.resource("dynamodb", region_name=region)
config_table = dynamodb.Table("agent-configurations")

# Extended thinking (Claude models only): the model writes out its reasoning before it
# answers or calls a tool, and the dashboard's "How the agent answered" box shows it.
# Thinking tokens are billed as output tokens; THINKING_BUDGET caps them per model call.
THINKING_BUDGET = 1024


def build_model():
    if "anthropic.claude" not in MODEL_ID:
        return MODEL_ID
    from strands.models import BedrockModel

    return BedrockModel(
        model_id=MODEL_ID,
        max_tokens=4096,
        additional_request_fields={
            "thinking": {"type": "enabled", "budget_tokens": THINKING_BUDGET},
            # Lets the model think again after each tool result, not only at the start.
            "anthropic_beta": ["interleaved-thinking-2025-05-14"],
        },
    )


MODEL = build_model()

# Tools will be injected here by the build system

# Initialize agent with configuration
# Keep this on one line: the build system adds the selected tools to it.
agent = Agent(model=MODEL, system_prompt=SYSTEM_PROMPT)

# Shared MCP tools from the platform's AgentCore Gateway (IAM-signed).
# If the Gateway can't be reached the agent still starts, without them.
MCP_GATEWAY_URL = "MCP_GATEWAY_URL_VALUE"
mcp_client = None


def attach_mcp_tools():
    global mcp_client
    if not MCP_GATEWAY_URL.startswith("https://"):
        return
    try:
        from mcp_proxy_for_aws.client import aws_iam_streamablehttp_client
        from strands.tools.mcp import MCPClient

        mcp_client = MCPClient(
            lambda: aws_iam_streamablehttp_client(
                endpoint=MCP_GATEWAY_URL, aws_service="bedrock-agentcore", aws_region=region
            )
        )
        mcp_client.start()
        mcp_tools = mcp_client.list_tools_sync()
        agent.tool_registry.process_tools(mcp_tools)
        app.logger.info(f"Loaded MCP tools: {[t.tool_name for t in mcp_tools]}")
    except Exception as e:
        app.logger.error(f"MCP tools unavailable, continuing without them: {e}")
        mcp_client = None


attach_mcp_tools()

# Steps: what the agent did for one request, in order (the model's reasoning, each tool
# call, then the answer), returned next to the answer so the dashboard can show it.
STEP_TEXT_LIMIT = 300
REASONING_TEXT_LIMIT = 2000


def shorten(text, limit=STEP_TEXT_LIMIT):
    return text if len(text) <= limit else text[:limit] + "..."


def reasoning_of(content, has_tool_call):
    # Thinking blocks, plus any text the model wrote before calling a tool.
    thinking, redacted = [], False
    for block in content:
        reasoning = block.get("reasoningContent")
        if reasoning:
            text = reasoning.get("reasoningText", {}).get("text", "")
            if text.strip():
                thinking.append(text.strip())
            elif "redactedContent" in reasoning:
                redacted = True
    said = [block["text"].strip() for block in content if has_tool_call and block.get("text", "").strip()]
    if not (thinking or said or redacted):
        return None
    return {
        "type": "reasoning",
        "thinking": shorten("\n\n".join(thinking), REASONING_TEXT_LIMIT),
        "said": shorten(" ".join(said), REASONING_TEXT_LIMIT),
        "redacted": redacted,
    }


def collect_steps(result, messages_before, traces_before):
    # Only look at messages and traces added by this request: the agent keeps history in a session.
    try:
        durations, model_seconds = {}, 0.0

        def walk(trace):
            nonlocal model_seconds
            seconds = trace.duration() or 0.0
            if trace.metadata.get("toolUseId"):
                durations[trace.metadata["toolUseId"]] = seconds
            elif trace.name == "stream_messages":
                model_seconds += seconds
            for child in trace.children:
                walk(child)

        for trace in result.metrics.traces[traces_before:]:
            walk(trace)

        steps, tool_steps = [], {}
        for message in agent.messages[messages_before:]:
            content = message.get("content", [])
            if message.get("role") == "assistant":
                calls = [block["toolUse"] for block in content if "toolUse" in block]
                reasoning = reasoning_of(content, bool(calls))
                if reasoning:
                    steps.append(reasoning)
                for call in calls:
                    step = {
                        "type": "tool",
                        "tool": call["name"],
                        "source": "mcp" if "___" in call["name"] else "inline",
                        "input": shorten(json.dumps(call.get("input", {}), default=str)),
                        "status": "unknown",
                        "result": "",
                        "seconds": round(durations.get(call["toolUseId"], 0.0), 2),
                    }
                    tool_steps[call["toolUseId"]] = step
                    steps.append(step)
            else:
                for block in content:
                    tool_result = block.get("toolResult")
                    if tool_result and tool_result.get("toolUseId") in tool_steps:
                        text = " ".join(
                            part["text"] if "text" in part else json.dumps(part.get("json", ""), default=str)
                            for part in tool_result.get("content", [])
                        )
                        tool_steps[tool_result["toolUseId"]].update(
                            status=tool_result.get("status", "unknown"), result=shorten(text)
                        )

        invocations = result.metrics.agent_invocations
        usage = invocations[-1].usage if invocations else {}
        steps.append(
            {
                "type": "answer",
                "model": MODEL_ID,
                "seconds": round(model_seconds, 2),
                "input_tokens": usage.get("inputTokens", 0),
                "output_tokens": usage.get("outputTokens", 0),
            }
        )
        return steps
    except Exception as e:
        app.logger.error(f"Could not collect steps: {e}")
        return []


def send_usage_to_sqs(input_tokens, output_tokens, total_tokens, user_message, response_message, tenant_id):
    """Send token usage metrics to SQS for tracking and billing"""
    try:
        message_body = {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.utcnow().isoformat(),
            "tenant_id": tenant_id,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "user_message": user_message,
            "response_message": response_message,
        }

        sqs.send_message(QueueUrl=QUEUE_URL, MessageBody=json.dumps(message_body))

        app.logger.info(
            f"Sent usage to SQS for tenant {tenant_id}: {input_tokens} input, {output_tokens} output tokens"
        )
    except Exception as e:
        app.logger.error(f"Failed to send usage to SQS: {str(e)}")


@app.entrypoint
def invoke(payload):
    """
    Agent entrypoint - handles incoming requests and returns responses.

    Supports tool usage when tools are selected during deployment.
    """
    # Extract message from payload (supports both 'message' and 'prompt' keys)
    user_message = payload.get("message") or payload.get("prompt", "Hello!")

    app.logger.info(f"Received request from tenant {TENANT_ID}")
    app.logger.info(f"User message: {user_message}")
    app.logger.info(f"Full payload: {json.dumps(payload)}")

    try:
        # Invoke agent (tools are automatically available if injected)
        messages_before = len(agent.messages)
        traces_before = len(agent.event_loop_metrics.traces)
        result = agent(user_message)
        steps = collect_steps(result, messages_before, traces_before)
        app.logger.info(f"Steps: {json.dumps(steps, default=str)}")

        # Extract response: text only (the model's reasoning is reported in the steps, not the answer)
        response_message = {
            "role": result.message.get("role", "assistant"),
            "content": [block for block in result.message.get("content", []) if "text" in block],
        }

        # Send usage metrics to SQS
        if hasattr(result, "metrics"):
            input_tokens = result.metrics.accumulated_usage.get("inputTokens", 0)
            output_tokens = result.metrics.accumulated_usage.get("outputTokens", 0)
            total_tokens = result.metrics.accumulated_usage.get("totalTokens", 0)

            app.logger.info(f"Token usage - Input: {input_tokens}, Output: {output_tokens}, Total: {total_tokens}")

            send_usage_to_sqs(
                input_tokens,
                output_tokens,
                total_tokens,
                user_message,
                response_message,
                TENANT_ID,
            )
        else:
            app.logger.warning("No metrics available in result")

        return {"result": response_message, "steps": steps}

    except Exception as e:
        error_message = f"Error processing request: {str(e)}"
        app.logger.error(error_message)
        return {"error": error_message}


if __name__ == "__main__":
    app.run()

