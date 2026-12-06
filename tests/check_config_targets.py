import pathlib
import sys

import yaml

root = pathlib.Path(__file__).resolve().parent.parent
missing = []
for cfg in sorted((root / "options").glob("*.yaml")):
    data = yaml.safe_load(cfg.read_text())
    stack = [data]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            target = node.get("target")
            if isinstance(target, str) and target.split(".")[0] in {"SUPIR", "sgm", "llava"}:
                parts = target.split(".")
                module = ".".join(parts[:-1])
                path = root / (module.replace(".", "/") + ".py")
                pkg = root / module.replace(".", "/") / "__init__.py"
                if not (path.is_file() or pkg.is_file()):
                    missing.append(f"{cfg.name}: {target} -> {path.relative_to(root)} not found")
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)

if missing:
    print("\n".join(missing))
    sys.exit(1)
print("all config targets resolve to files in the repo")
