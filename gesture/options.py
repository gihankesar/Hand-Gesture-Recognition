"""Model vocabulary shared with Studio without importing scikit-learn."""

from .views import MODES

ALGORITHMS = ("logistic", "knn", "svm", "forest", "boost")
FAMILIES = ("thumb", "geometry", "local", "hybrid")
REPRESENTATIONS = (*MODES, "paired", "consensus", "weighted", "orientation")
VERSION = "gesture.classifier/1"
