from setuptools import find_packages, setup

setup(
    name="intentdsl-bench",
    version="0.3.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    include_package_data=True,
    entry_points={
        "console_scripts": [
            "intent-bench = intent_bench.cli:main",
            "intent-bench-mcp = intent_bench.mcp_server:main",
        ],
    },
    python_requires=">=3.10",
)
