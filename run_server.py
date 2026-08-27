import subprocess
import sys
import os

if __name__ == "__main__":
    os.chdir(r"d:\New folder (4)")
    # Run streamlit with null stdin and piped stdout/stderr
    cmd = [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true", "--server.port", "8501", "--server.address", "127.0.0.1"]
    with open("streamlit_server.log", "w", encoding="utf-8") as out:
        p = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        )
        print(f"Streamlit started with PID: {p.pid}")
