from pathlib import Path

ROOT = Path.cwd()

DIRECTORIES = [
    "app",
    "app/agents",
    "app/services",
    "app/static",
    "app/templates",
    "data",
    "rails",
]

FILES = [
    ".env",
    "app/agents/workflow.py",
    "app/config.py",
    "app/db.py",
    "app/main.py",
    "app/services/aws_client.py",
    "app/services/facts.py",
    "app/services/guardrails.py",
    "app/services/llm.py",
    "app/services/memory.py",
    "app/static/app.js",
    "app/static/style.css",
    "app/templates/index.html",
    "app/__init__.py",
    "data/orders.json",
    "data/policies.json",
    "rails/config.yml",
    "rails/rails.co",
]


def main():
    for dir in DIRECTORIES:
        path = ROOT / dir
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)

    for file in FILES:
        path = ROOT / file
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    print("Project structure created!")


if __name__ == "__main__":
    main()
