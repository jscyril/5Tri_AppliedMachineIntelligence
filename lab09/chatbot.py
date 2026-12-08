"""Simple offline chatbot using a local Ollama model.

Usage:  python chatbot.py [model]      (default: llama3.2:3b)
Needs:  ollama running locally and the model pulled (`ollama pull llama3.2:3b`).
"""
import json
import sys
import urllib.request

URL = "http://localhost:11434/api/chat"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "llama3.2:3b"


def chat(messages):
    """Send the conversation to Ollama and stream the reply to the terminal."""
    req = urllib.request.Request(
        URL,
        data=json.dumps({"model": MODEL, "messages": messages, "stream": True}).encode(),
        headers={"Content-Type": "application/json"},
    )
    reply = ""
    with urllib.request.urlopen(req) as resp:
        for line in resp:  # Ollama streams one JSON object per line
            chunk = json.loads(line)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            piece = chunk.get("message", {}).get("content", "")
            print(piece, end="", flush=True)
            reply += piece
            if chunk.get("done"):
                secs = chunk.get("eval_duration", 0) / 1e9
                if secs:
                    print(f"\n  [{chunk['eval_count'] / secs:.1f} tokens/s]", end="")
    print()
    return reply


def main():
    print(f"Offline chatbot ({MODEL}). Type 'exit' to quit, 'clear' to reset memory.\n")
    messages = [{"role": "system", "content": "You are a helpful, concise assistant."}]
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() in ("exit", "quit"):
            break
        if query.lower() == "clear":
            del messages[1:]
            print("(history cleared)\n")
            continue
        if not query:
            continue
        messages.append({"role": "user", "content": query})
        print("Bot: ", end="", flush=True)
        try:
            messages.append({"role": "assistant", "content": chat(messages)})
        except Exception as e:  # server down / model missing: keep the session alive
            messages.pop()
            print(f"\n[error] {e}  (is `ollama serve` running and `{MODEL}` pulled?)")
        print()


if __name__ == "__main__":
    main()
