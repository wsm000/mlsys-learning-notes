"""Read-only package and client API metadata; never print credentials."""
import importlib.metadata as md
import importlib.util
import inspect
import json
import sys

result = {"python": sys.version.split()[0], "packages": {}}
for name in ["pytrio", "swanlab", "numpy", "transformers", "httpx", "datasets", "python-dotenv", "requests"]:
    try:
        result["packages"][name] = md.version(name)
    except md.PackageNotFoundError:
        result["packages"][name] = None
try:
    import pytrio
    result["pytrio_public_names"] = [x for x in dir(pytrio) if not x.startswith("_")]
    if hasattr(pytrio, "ServiceClient"):
        result["service_client_signature"] = str(inspect.signature(pytrio.ServiceClient))
        result["service_client_methods"] = [x for x in dir(pytrio.ServiceClient) if not x.startswith("_")]
except Exception as exc:
    result["pytrio_import_error_type"] = type(exc).__name__
print(json.dumps(result, indent=2))
