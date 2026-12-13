"""Groq LLM integration and the tool-calling agent loop.

Flow:
    user message -> Groq -> tool call -> Python validation -> MongoDB
                 -> tool result -> Groq -> final answer

Read-only tools run immediately. Write tools are validated and returned
as a "pending action" so the Streamlit app can ask for confirmation.
"""

import json
import re

from groq import Groq

from chatbot import prompts, tools
from config import settings


class ChatbotError(Exception):
    """A friendly error for the chat interface."""


_client = None

YES_PATTERN = re.compile(
    r"^\s*(y|yes|yeah|yep|yup|sure|ok|okay|confirm(ed)?|proceed|"
    r"do it|book it|go ahead|please do|that'?s right|correct)\b",
    re.IGNORECASE,
)
NO_PATTERN = re.compile(
    r"^\s*(n|no|nope|nah|cancel|don'?t|do not|stop|not now)\b",
    re.IGNORECASE,
)


def get_groq_client():
    """Create (or return) the Groq client."""
    global _client
    if not settings.GROQ_API_KEY:
        raise ChatbotError(
            "GROQ_API_KEY is not set. Add it to your .env file and restart "
            "the app. You can create a key at https://console.groq.com."
        )
    if _client is None:
        _client = Groq(api_key=settings.GROQ_API_KEY)
    return _client


def is_confirmation(text):
    """True when the user is clearly saying yes."""
    return bool(YES_PATTERN.match(text or ""))


def is_rejection(text):
    """True when the user is clearly saying no."""
    return bool(NO_PATTERN.match(text or ""))


def _create_completion(messages):
    """Call the Groq chat completion endpoint with tools."""
    client = get_groq_client()
    try:
        return client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=messages,
            tools=tools.TOOLS,
            tool_choice="auto",
            temperature=0.2,
            max_tokens=1024,
        )
    except Exception as exc:
        raise ChatbotError(f"Groq API request failed: {exc}")


def _parse_arguments(raw_arguments):
    """Parse the JSON string returned by the LLM."""
    if not raw_arguments:
        return {}, None
    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError:
        return None, "I could not read the tool arguments. Please rephrase."
    if not isinstance(arguments, dict):
        return None, "Tool arguments must be a JSON object."
    return arguments, None


def _serialize_tool_call(call):
    """Convert a Groq tool call back into the OpenAI-style message format."""
    return {
        "id": call.id,
        "type": "function",
        "function": {
            "name": call.function.name,
            "arguments": call.function.arguments or "{}",
        },
    }


def _history_messages(history):
    """Keep only simple user/assistant messages for the API request."""
    messages = []
    for item in history[-settings.HISTORY_LIMIT:]:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content:
            messages.append({"role": role, "content": content})
    return messages


def run_chat_agent(user_message, history, user_name):
    """Run one user turn through the tool-calling loop.

    Returns:
        {"reply": str, "pending_action": dict or None}
    """
    messages = [
        {"role": "system", "content": prompts.build_system_prompt(user_name)}
    ]
    messages.extend(_history_messages(history))
    messages.append({"role": "user", "content": user_message})

    for _ in range(settings.MAX_TOOL_ROUNDS):
        response = _create_completion(messages)

        try:
            message = response.choices[0].message
        except (AttributeError, IndexError):
            raise ChatbotError("The AI returned an unexpected response.")

        tool_calls = list(message.tool_calls or [])
        if not tool_calls:
            reply = (message.content or "").strip()
            return {
                "reply": reply
                or "I'm not sure how to help with that. Could you rephrase?",
                "pending_action": None,
            }

        tool_results = []
        pending_action = None

        for call in tool_calls:
            name = call.function.name
            arguments, argument_error = _parse_arguments(call.function.arguments)

            if name in tools.WRITE_TOOLS:
                if argument_error:
                    tool_results.append(
                        (call, {"ok": False, "message": argument_error})
                    )
                    continue

                pending_action, error_result = tools.build_pending_action(
                    name, arguments, user_name
                )
                if pending_action:
                    break
                tool_results.append((call, error_result))
            else:
                if argument_error:
                    tool_results.append(
                        (call, {"ok": False, "message": argument_error})
                    )
                    continue
                result = tools.execute_read_tool(name, arguments, user_name)
                tool_results.append((call, result))

        if pending_action:
            return {
                "reply": prompts.build_confirmation_message(pending_action),
                "pending_action": pending_action,
            }

        # Send the tool results back so the LLM can write the final answer.
        messages.append(
            {
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    _serialize_tool_call(call) for call, _ in tool_results
                ],
            }
        )
        for call, result in tool_results:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result, default=str),
                }
            )

    raise ChatbotError(
        "The assistant used too many steps without finishing. Please try a "
        "simpler request."
    )


def preview_intent_and_entities(user_message):
    """Make one LLM call and return the chosen tool and its arguments.

    This is used only by the evaluation module. It never executes a tool,
    so no database changes happen during evaluation.
    """
    messages = [
        {
            "role": "system",
            "content": prompts.build_system_prompt("Evaluation User"),
        },
        {"role": "user", "content": user_message},
    ]
    response = _create_completion(messages)

    try:
        message = response.choices[0].message
    except (AttributeError, IndexError):
        raise ChatbotError("The AI returned an unexpected response.")

    tool_calls = list(message.tool_calls or [])
    if not tool_calls:
        return {"tool": None, "arguments": {}}

    call = tool_calls[0]
    arguments, _ = _parse_arguments(call.function.arguments)
    return {
        "tool": call.function.name,
        "arguments": arguments or {},
    }
