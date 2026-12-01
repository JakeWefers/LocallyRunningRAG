import os
import sys


def local_connections_only(event, args):
    """Reject outbound TCP/DNS to anything except the local Ollama endpoint.

    This is a process-level network boundary, not a sandbox for hostile Python.
    The application never evaluates model-generated code.
    """
    if event == "socket.connect":
        address = args[1]
        if not isinstance(address, tuple) or address[0] not in {"127.0.0.1", "::1"} or address[1] != 11434:
            raise PermissionError("Offline mode: only the local Ollama connection is allowed.")
    if event == "socket.getaddrinfo" and args[0] not in {"127.0.0.1", "::1", "localhost", None}:
        raise PermissionError("Offline mode: external DNS is disabled.")


def main():
    os.umask(0o077)
    os.environ["OTEL_SDK_DISABLED"] = "true"
    os.environ["DO_NOT_TRACK"] = "1"
    sys.addaudithook(local_connections_only)
    import uvicorn
    uvicorn.run("local_rag.app:app", host="127.0.0.1", port=8766, access_log=False)


if __name__ == "__main__":
    main()

