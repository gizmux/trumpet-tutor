"""homr imports requests only to download its models, which the web app ships
with the page instead. This empty stand-in keeps the import working offline."""


def get(*args, **kwargs):
    raise RuntimeError("No network downloads in the offline app")
