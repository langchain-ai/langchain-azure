# langchain-azure-postgresql

`langchain-azure-postgresql` is a Python package that implements both asynchronous
and synchronous `VectorStore` support for Azure Database for PostgreSQL. Specifically,
this package adds support for

1. Microsoft Entra ID (formerly Azure AD) authentication when connecting to your
   Azure Database for PostgreSQL instances, and,
1. DiskANN indexing algorithm when indexing your (semantic) vectors.

This way, you can leverage your Azure Database for PostgreSQL instances as secure
and fast vector stores for your LangChain workflows.

> [!NOTE]
> `langchain-azure-postgresql` currently supports Python 3.11 and above.

## Installation

To install `langchain-azure-postgresql`, you need to install the necessary Python
packages:

```cmd
$ python3 -m pip install langchain langchain-azure-postgresql langchain-openai
# logs stripped for brevity
```

## Usage

Once the packages are installed, you can use Azure Database for PostgreSQL instances
as vector stores:

```python
import os

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from langchain_azure_postgresql.common import AzurePGConnectionPool, ConnectionInfo
from langchain_azure_postgresql.langchain import AzurePGVectorStore

documents = [
    Document(
        page_content="Dogs are great companions, known for their loyalty and friendliness.",
        metadata={"source": "mammal-pets-doc"},
    ),
    Document(
        page_content="Cats are independent pets that often enjoy their own space.",
        metadata={"source": "mammal-pets-doc"},
    ),
]

host = os.getenv("PGHOST", "localhost")
connection_pool = AzurePGConnectionPool(azure_conn_info=ConnectionInfo(host=host))

embedding = OpenAIEmbeddings(model="text-embedding-3-small")

vector_store = AzurePGVectorStore(connection_pool=connection_pool, embedding=embedding)

vector_store.add_documents(documents)
```

The code snippet above will try to connect to your PostgreSQL `host`, as defined
by the environment variable `PGHOST`, and fall back to connecting to `localhost`
if the environment variable is not defined. By default, `ConnectionInfo` objects
try to use Microsoft Entra ID to login to the PostgreSQL instances/hosts.

Please see the documentation for more details on configuring various classes
provided by `langchain-azure-postgresql`.

## Development

The development environment for this package is managed by [`uv`][uv-link], an
up-and-coming and versatile Python package and project manager.

To create the development environment, you first need to install `uv` in your
development environment (unless you are using the development container setup
as provided by this repository). Once `uv` is properly installed and set up,
you can run the following commands to synchronize and activate the development
environment:

```cmd
$ uv sync --all-extras # synchronize the development environment from uv.lock
# logs stripped for brevity
$ source .venv/bin/activate # or, as appropriate for your shell, e.g., fish
```

Once the development environment is synchronized and activated, you can start
contributing changes to the package. The Makefile runs tools directly through
`uv` in the selected Python environment:

```cmd
$ make help    # list available commands (also the default for make)
$ make test    # run tests and package doctests
$ make lint    # run lint checks
$ make format  # format Python code and sort imports
$ make type    # run type checks
$ make package # build and check distributions
$ make vuln    # check dependencies for vulnerabilities
```

As before, the Makefile lint targets report findings without failing the build.
CI runs `make lint_package` for package sources and `make lint_tests` for tests.

`make test` and `make tests` run the full test suite and package doctests once in
the selected environment. The `integration_test` and `integration_tests` targets
run only compile-marked integration tests, rather than repeating the full suite.

The shared CI matrix selects Python 3.11 and 3.14; the package continues to support
Python 3.11 through 3.14. Set the PostgreSQL connection environment variables to
run the database-backed tests:

```cmd
$ PGHOST=<host>.postgres.database.azure.com PGPASSWORD='your_password' make test
# logs stripped for brevity
```

To select individual tests, pass pytest arguments through `TEST_FILE`, for example
`make test TEST_FILE=tests/langchain/test_shared.py`.

For more information on the supported test flags and environment variables, please
check the output of `pytest --help`.

[uv-link]: https://docs.astral.sh/uv/

## Changelog

- **1.1.1**:

  - We relaxed the upper bounds on third-party dependencies, including `aiohttp`, `azure-identity`, `numpy`, `pgvector`, `psycopg`, `pydantic`, `simsimd`, and `typing-extensions`, so the package can be installed alongside newer major versions. [#1222](https://github.com/langchain-ai/langchain-azure/pull/1222)

- **1.0.2**:

  - We raised the minimum supported Python version from 3.10 to 3.11 in accordance with the repository's Python support policy. Users running Python 3.10 must upgrade their runtime to install this release. [#1021](https://github.com/langchain-ai/langchain-azure/pull/1021)
  - We added Python 3.14 to the supported runtime and test matrix. [#1021](https://github.com/langchain-ai/langchain-azure/pull/1021)
