
import logging
from pathlib import Path
from ucimlrepo import fetch_ucirepo

LOG_PATH = Path("logs/project.log")
LOG_PATH.parent.mkdir(exist_ok=True, parents=True)

logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


def load_data():
    logger.info("Dataset loading")

    try:
        dataset = fetch_ucirepo(id=563)

        X = dataset.data.features
        y = dataset.data.targets

        if len(X) != len(y):
            raise ValueError("X and y have different lengths")

        logger.info("Dataset loaded: %s rows", len(X))
        return X, y

    except Exception:
        logger.exception("Loading dataset failed")
        raise


if __name__ == "__main__":
    X, y = load_data()

    print(X.head())
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Target distribution:")
    print(y.value_counts())