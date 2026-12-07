"""SSL certificate bundle fix for Windows Python environments."""

import os
import ssl
import certifi

_CA_BUNDLE = certifi.where()
os.environ.setdefault("SSL_CERT_FILE", _CA_BUNDLE)
os.environ.setdefault("REQUESTS_CA_BUNDLE", _CA_BUNDLE)
os.environ.setdefault("CURL_CA_BUNDLE", _CA_BUNDLE)
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=_CA_BUNDLE)
