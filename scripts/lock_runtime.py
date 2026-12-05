"""Record installed training dependencies, without Windows-only Jupyter packages."""
from importlib.metadata import version
from pathlib import Path

PACKAGES = (
    "numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl",
    "boto3", "botocore", "s3transfer", "jmespath", "python-dotenv",
    "python-dateutil", "six", "urllib3",
)


def main():
    lines = [f"{name}=={version(name)}" for name in PACKAGES]
    path = Path(__file__).resolve().parents[1] / "requirements.runtime.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Created {path.name} ({len(lines)} pinned dependencies)")


if __name__ == "__main__":
    main()
