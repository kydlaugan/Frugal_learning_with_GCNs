#!/bin/bash

# Script pour exécuter les expériences GCN et collecter les métriques
# Ce script compile et exécute tous les variants de GCN avec différentes configurations

set -e  # Exit on any error

# Configuration des couleurs pour l'affichage
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Fonction pour afficher les messages colorés
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Répertoires de travail
# Obtenir le répertoire du script bash (portable sur toutes les machines)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$SCRIPT_DIR"
RESULTS_DIR="$BASE_DIR/experiment_results"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# Créer le répertoire de résultats
mkdir -p "$RESULTS_DIR"

# Datasets disponibles
DATASETS=("Data20")

# Versions de précision
VERSIONS=("32bits" "64bits")

# Types d'implémentation
SEQ_IMPLEMENTATIONS=("seq_normal" "seq_csr" "seq_csc")
PARALLEL_IMPLEMENTATIONS=("parallel_normal" "parallel_csr" "parallel_csc")

# Nombres de threads à tester (de 2 à 32 avec pas de 2)
THREAD_COUNTS=($(seq 2 2 32))

# Nombre d'exécutions par configuration
NUM_RUNS=3

log_info "Début des expériences GCN - $(date)"
log_info "Résultats seront sauvegardés dans: $RESULTS_DIR"

# Fonction pour modifier NUM_THREADS dans graph.h
modify_num_threads() {
    local version=$1
    local num_threads=$2
    local graph_h_path="$BASE_DIR/Parallel_GCNs_${version}/graph/graph.h"
    
    # Backup original file
    cp "$graph_h_path" "$graph_h_path.backup"
    
    # Modify NUM_THREADS
    sed -i "s/#define NUM_THREADS.*/#define NUM_THREADS $num_threads/" "$graph_h_path"
    
    log_info "Modifié NUM_THREADS à $num_threads dans $graph_h_path"
}

# Fonction pour restaurer NUM_THREADS
restore_num_threads() {
    local version=$1
    local graph_h_path="$BASE_DIR/Parallel_GCNs_${version}/graph/graph.h"
    
    if [ -f "$graph_h_path.backup" ]; then
        mv "$graph_h_path.backup" "$graph_h_path"
        log_info "Restauré NUM_THREADS original pour $version"
    fi
}

# Fonction pour compiler un programme
compile_program() {
    local version=$1
    local implementation=$2
    local work_dir="$BASE_DIR/Parallel_GCNs_${version}"
    
    cd "$work_dir"
    
    local source_file="main_${implementation}.c"
    local executable="main_${implementation}"
    
    if [ ! -f "$source_file" ]; then
        log_error "Fichier source $source_file non trouvé dans $work_dir"
        return 1
    fi
    
    log_info "Compilation de $source_file ($version)"
    
    # Compilation avec optimisation
    gcc -O3 -o "$executable" "$source_file" \
        graph/graph.c matrix/matrix.c \
        layer/layer.c activation/activation.c \
        metrics/metric.c optimizer/optimizer.c \
        -lm -lpthread 2>&1
    
    if [ $? -eq 0 ]; then
        log_success "Compilation réussie: $executable"
        return 0
    else
        log_error "Échec de compilation pour $source_file"
        return 1
    fi
}

# Fonction pour extraire les métriques de la sortie
extract_metrics() {
    local output="$1"
    local dataset="$2"
    local version="$3"
    local implementation="$4"
    local threads="$5"
    local run="$6"
    
    # Extraire les métriques avec des expressions régulières robustes
    local execution_time=$(echo "$output" | grep -oP "Execution time: \K[0-9]+\.[0-9]+")
    local cache_references=$(echo "$output" | grep -oP "Cache references: \K[0-9]+")
    local cache_misses=$(echo "$output" | grep -oP "Cache misses: \K[0-9]+")
    local cache_miss_ratio=$(echo "$output" | grep -oP "Cache miss ratio: \K[0-9]+\.[0-9]+")
    local energy_consumption=$(echo "$output" | grep -oP "Energy consumption: \K[0-9]+\.[0-9]+")
    local test_accuracy=$(echo "$output" | grep -oP "Test Accuracy: \K[0-9]+\.[0-9]+")
    
    # Valeurs par défaut si non trouvées
    execution_time=${execution_time:-"N/A"}
    cache_references=${cache_references:-"N/A"}
    cache_misses=${cache_misses:-"N/A"}
    cache_miss_ratio=${cache_miss_ratio:-"N/A"}
    energy_consumption=${energy_consumption:-"N/A"}
    test_accuracy=${test_accuracy:-"N/A"}
    
    echo "$dataset,$version,$implementation,$threads,$run,$execution_time,$cache_references,$cache_misses,$cache_miss_ratio,$energy_consumption,$test_accuracy"
}

# Fonction pour exécuter un programme
run_program() {
    local version=$1
    local implementation=$2
    local dataset=$3
    local threads=$4
    local run=$5
    
    local work_dir="$BASE_DIR/Parallel_GCNs_${version}"
    local executable="main_${implementation}"
    
    cd "$work_dir"
    
    if [ ! -f "$executable" ]; then
        log_error "Exécutable $executable non trouvé"
        return 1
    fi
    
    # Chemins des données
    local train_data="Data/${dataset}/X_train.csv"
    local train_labels="Data/${dataset}/y_train.csv"
    local test_data="Data/${dataset}/X_test.csv"
    local test_labels="Data/${dataset}/y_test.csv"
    
    # Vérifier que les fichiers de données existent
    for file in "$train_data" "$train_labels" "$test_data" "$test_labels"; do
        if [ ! -f "$file" ]; then
            log_error "Fichier de données $file non trouvé"
            return 1
        fi
    done
    
    log_info "Exécution: $executable ($version, $dataset, threads=$threads, run=$run)"
    
    # Exécuter le programme SANS TIMEOUT
    local output
    output=$(./"$executable" "$train_data" "$train_labels" "$test_data" "$test_labels" 2>&1)
    local exit_code=$?
    
    if [ $exit_code -ne 0 ]; then
        log_error "Échec d'exécution pour $executable (code de sortie: $exit_code)"
        return 1
    fi
    
    # Extraire et sauvegarder les métriques
    local metrics=$(extract_metrics "$output" "$dataset" "$version" "$implementation" "$threads" "$run")
    echo "$metrics" >> "$RESULTS_DIR/metrics_${TIMESTAMP}.csv"
    
    log_success "Exécution terminée avec succès"
    return 0
}

# Créer le fichier CSV avec les en-têtes
CSV_FILE="$RESULTS_DIR/metrics_${TIMESTAMP}.csv"
echo "Dataset,Version,Implementation,Threads,Run,ExecutionTime,CacheReferences,CacheMisses,CacheMissRatio,EnergyConsumption,TestAccuracy" > "$CSV_FILE"

log_info "Fichier CSV créé: $CSV_FILE"

# Boucle principale des expériences
for version in "${VERSIONS[@]}"; do
    log_info "Traitement de la version: Parallel_GCNs_${version}"
    
    # Compiler les implémentations séquentielles
    for impl in "${SEQ_IMPLEMENTATIONS[@]}"; do
        if ! compile_program "$version" "$impl"; then
            log_warning "Compilation échouée pour $impl ($version), passage au suivant"
            continue
        fi
    done
    
    # Compiler les implémentations parallèles (une seule fois, on modifiera juste NUM_THREADS)
    for impl in "${PARALLEL_IMPLEMENTATIONS[@]}"; do
        if ! compile_program "$version" "$impl"; then
            log_warning "Compilation échouée pour $impl ($version), passage au suivant"
            continue
        fi
    done
    
    # Exécuter les expériences
    for dataset in "${DATASETS[@]}"; do
        log_info "Dataset: $dataset"
        
        # Expériences séquentielles
        for impl in "${SEQ_IMPLEMENTATIONS[@]}"; do
            for run in $(seq 1 $NUM_RUNS); do
                if ! run_program "$version" "$impl" "$dataset" "1" "$run"; then
                    log_warning "Échec d'exécution pour $impl ($version, $dataset, run $run)"
                fi
            done
        done
        
        # Expériences parallèles avec différents nombres de threads
        for impl in "${PARALLEL_IMPLEMENTATIONS[@]}"; do
            for threads in "${THREAD_COUNTS[@]}"; do
                # Modifier NUM_THREADS et recompiler
                modify_num_threads "$version" "$threads"
                
                if ! compile_program "$version" "$impl"; then
                    log_warning "Recompilation échouée pour $impl avec $threads threads"
                    continue
                fi
                
                # Exécuter les runs
                for run in $(seq 1 $NUM_RUNS); do
                    if ! run_program "$version" "$impl" "$dataset" "$threads" "$run"; then
                        log_warning "Échec d'exécution pour $impl ($version, $dataset, $threads threads, run $run)"
                    fi
                done
                
                # Restaurer NUM_THREADS original
                restore_num_threads "$version"
            done
        done
    done
done

log_success "Toutes les expériences sont terminées!"
log_info "Résultats sauvegardés dans: $CSV_FILE"

# Générer un résumé statistique
SUMMARY_FILE="$RESULTS_DIR/summary_${TIMESTAMP}.txt"
{
    echo "=== RÉSUMÉ DES EXPÉRIENCES GCN ==="
    echo "Date: $(date)"
    echo "Nombre total d'exécutions: $(tail -n +2 "$CSV_FILE" | wc -l)"
    echo ""
    echo "=== RÉPARTITION PAR VERSION ==="
    tail -n +2 "$CSV_FILE" | cut -d',' -f2 | sort | uniq -c
    echo ""
    echo "=== RÉPARTITION PAR IMPLÉMENTATION ==="
    tail -n +2 "$CSV_FILE" | cut -d',' -f3 | sort | uniq -c
    echo ""
    echo "=== RÉPARTITION PAR DATASET ==="
    tail -n +2 "$CSV_FILE" | cut -d',' -f1 | sort | uniq -c
    echo ""
    echo "=== RÉPARTITION PAR NOMBRE DE THREADS ==="
    tail -n +2 "$CSV_FILE" | cut -d',' -f4 | sort | uniq -c
} > "$SUMMARY_FILE"

log_success "Résumé généré: $SUMMARY_FILE"

# Afficher un aperçu des résultats
echo ""
log_info "Aperçu des premiers résultats:"
head -n 6 "$CSV_FILE" | column -t -s','

echo ""
log_info "Script terminé avec succès!"
