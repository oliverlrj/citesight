from setuptools import setup, find_packages

setup(
    name="sc4052",
    version="0.1.0",
    packages=find_packages(include=["citesight", "citesight.*"]),
)
