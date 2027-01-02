import pytest
import os
import tempfile


@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """Sets environment variables for testing."""
    os.environ["MLFLOW_TRACKING_URI"] = "http://localhost:5000"
    os.environ["AIRFLOW_BASE_URL"] = "http://localhost:8080/api/v1"
    os.environ["ALLOWED_NAMESPACE"] = "mlops-app"


@pytest.fixture
def sample_csv():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("offset,duration,channel,accepted\n-1,2,web,accept\n")
        temp_path = f.name
    yield temp_path
    if os.path.exists(temp_path):
        os.remove(temp_path)
