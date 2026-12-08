#!/usr/bin/env python
# VIAME patch: upstream ships no packaging and names its top-level package
# "engine". This installs it as "deimv2" (its imports are all relative) with
# the model configurations beside it as deimv2.configs. Runtime dependencies
# are listed in cmake/add_project_python_deps.cmake.

import setuptools

packages = ["deimv2"] + [
    "deimv2." + name for name in setuptools.find_packages("engine")]

setuptools.setup(
    name="deimv2",
    version="2.0.0",
    url="https://github.com/Intellindust-AI-Lab/DEIMv2",
    packages=packages + ["deimv2.configs"],
    package_dir={"deimv2": "engine", "deimv2.configs": "configs"},
    package_data={"deimv2.configs": ["*.yml", "*/*.yml"]},
    python_requires=">=3.8",
    install_requires=[],
    classifiers=[
        "Programming Language :: Python :: 3", "Operating System :: OS Independent",
        "License :: OSI Approved :: Apache Software License",
    ],
)
