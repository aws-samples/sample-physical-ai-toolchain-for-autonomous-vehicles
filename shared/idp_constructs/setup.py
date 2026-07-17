from setuptools import setup

# Flat layout: this setup.py sits inside the idp_constructs package directory,
# so we declare the package explicitly and map it to the current directory
# rather than relying on find_packages() (which would look for sub-packages).
setup(
    name="idp-constructs",
    version="0.1.0",
    packages=["idp_constructs"],
    package_dir={"idp_constructs": "."},
    package_data={"idp_constructs": ["py.typed"]},
    install_requires=["aws-cdk-lib>=2.170.0", "constructs>=10.0.0"],
    python_requires=">=3.10",
)
