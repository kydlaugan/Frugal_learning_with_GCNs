from carbontracker.tracker import CarbonTracker
import subprocess
import sys

# Configuration de CarbonTracker
# Spécifiez une intensité carbone manuelle (par exemple, pour Yaoundé, si connue)
tracker = CarbonTracker(
    epochs=1,
    log_dir="./carbon_logs",
)

# Début de la mesure pour une "époque"
tracker.epoch_start()

# Exécuter le programme C
try:
    result = subprocess.run(["sudo", "./main", "Data/Data10/X_train.csv", "Data/Data10/y_train.csv", "Data/Data10/X_test.csv", "Data/Data10/y_test.csv"], check=True, capture_output=True, text=True)
    print(result.stdout)
except subprocess.CalledProcessError as e:
    print(f"Erreur lors de l'exécution du programme C : {e}")
    sys.exit(1)

# Fin de la mesure pour l'époque
tracker.epoch_end()

# Arrêter le suivi pour obtenir les résultats finaux
tracker.stop()