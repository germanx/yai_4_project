import httpx


response = httpx.get("http://localhost:8000/health")
response.raise_for_status()