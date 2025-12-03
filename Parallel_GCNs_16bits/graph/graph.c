#include "graph.h"

int numberOfLines(const char* file) {
    FILE* fichier = fopen(file, "r");
    if (fichier == NULL) {
        perror("Erreur : Impossible d'ouvrir le fichier");
        exit(EXIT_FAILURE);
    }

    int cpt = 0;
    char chaine[TAILLE_MAX];

    while (fgets(chaine, TAILLE_MAX, fichier) != NULL) {
        // Incrémenter seulement si un '\n' est trouvé ou si c'est la fin du fichier
        if (strchr(chaine, '\n') != NULL || feof(fichier)) {
            cpt++;
        }
    }

    // Compter la dernière ligne si elle n'a pas de '\n' final
    if (strlen(chaine) > 0 && strchr(chaine, '\n') == NULL) {
        cpt++;
    }

    fclose(fichier);
    return cpt;
}

void initGraph(Graph* graph, int max_nodes) {
    memset(graph->number_of_nodes, 0, sizeof(node_id_t));
    memset(graph->number_of_edges, 0, sizeof(edge_id_t));
    graph->nodes = (Node*)malloc(max_nodes * sizeof(Node));
    graph->edges = (Edge*)malloc(max_nodes * max_nodes * sizeof(Edge)); // Allocation maximale possible
    for (int i = 0; i < max_nodes; i++) {
        // Stocker l'identifiant du noeud dans le tableau d'octets
        graph->nodes[i].num_features = 0;
        graph->nodes[i].features = NULL;
        // Conversion de l'indice en node_id_t
        graph->nodes[i].num_node[0] = (unsigned char)((i >> 8) & 0xFF);
        graph->nodes[i].num_node[1] = (unsigned char)(i & 0xFF);
    }
}

void addNode(Graph* graph, float* features, int num_features) {
    // Récupérer l'index à partir du node_id_t
    int index = (graph->number_of_nodes[0] << 8) | graph->number_of_nodes[1];
    graph->nodes[index].num_features = num_features;
    graph->nodes[index].features = (float*)malloc(num_features * sizeof(float));
    for (int i = 0; i < num_features; i++) {
        graph->nodes[index].features[i] = features[i];
    }
    // Incrémenter node_id_t
    unsigned short id = (graph->number_of_nodes[0] << 8) | graph->number_of_nodes[1];
    id++;
    graph->number_of_nodes[0] = (id >> 8) & 0xFF;
    graph->number_of_nodes[1] = id & 0xFF;
}

// Fonction pour lire le fichier CSV et construire le graphe

int readCSVAndBuildGraph(const char* filename, Graph* graph) {
    FILE* file = fopen(filename, "r");
    if (!file) {
        perror("Erreur lors de l'ouverture du fichier");
        return -1;
    }

    char line[TAILLE_MAX];
    int node_count = 0;

    // Première passe pour compter le nombre de nœuds
    while (fgets(line, sizeof(line), file)) {
        if (strlen(line) > 1) { // Ignorer les lignes vides
            node_count++;
        }
    }
    
    rewind(file); // Retour au début du fichier
    initGraph(graph, node_count);

    // Seconde passe pour lire les données
    while (fgets(line, sizeof(line), file)) {
        if (strlen(line) < 2) continue; // Ignorer les lignes vides

        // Compter le nombre de caractéristiques
        int num_features = 1;
        for (char* p = line; *p; p++) {
            if (*p == ',') num_features++;
        }

        // Allouer et lire les valeurs
        float* features = malloc(num_features * sizeof(float));
        if (!features) {
            perror("Erreur d'allocation de mémoire");
            fclose(file);
            freeGraph(graph);
            return -1;
        }

        char* token = strtok(line, ",");
        int index = 0;
        while (token && index < num_features) {
            char* endptr;
            features[index] = strtold(token, &endptr);
            
            if (endptr == token) {
                fprintf(stderr, "Avertissement: valeur invalide dans la ligne\n");
                features[index] = 0.0L;
            }
            
            index++;
            token = strtok(NULL, ",");
        }

        // Appel simple à addNode (sans vérification de retour)
        addNode(graph, features, num_features);
        
        free(features);
    }

    fclose(file);
    return node_count;
}
float cosine_similarity(float* vec_a, float* vec_b, int length) {
    float dot_product = 0.0;
    float norm_a = 0.0;
    float norm_b = 0.0;

    // Optimisation vectorielle : traitement par chunks de 4
    int vectorized_length = (length / 4) * 4;
    
    // Traitement vectorisé
    for (int i = 0; i < vectorized_length; i += 4) {
        float dp1 = vec_a[i] * vec_b[i];
        float dp2 = vec_a[i+1] * vec_b[i+1];
        float dp3 = vec_a[i+2] * vec_b[i+2];
        float dp4 = vec_a[i+3] * vec_b[i+3];
        
        dot_product += dp1 + dp2 + dp3 + dp4;
        
        norm_a += vec_a[i] * vec_a[i] + vec_a[i+1] * vec_a[i+1] + 
                  vec_a[i+2] * vec_a[i+2] + vec_a[i+3] * vec_a[i+3];
        norm_b += vec_b[i] * vec_b[i] + vec_b[i+1] * vec_b[i+1] + 
                  vec_b[i+2] * vec_b[i+2] + vec_b[i+3] * vec_b[i+3];
    }
    
    // Traitement des éléments restants
    for (int i = vectorized_length; i < length; i++) {
        dot_product += vec_a[i] * vec_b[i];
        norm_a += vec_a[i] * vec_a[i];
        norm_b += vec_b[i] * vec_b[i];
    }

    if (norm_a == 0 || norm_b == 0) {
        return 0; // Éviter la division par zéro
    }

    return dot_product / (sqrtf(norm_a) * sqrtf(norm_b));
}

void connect_nodes_based_on_similarity(Graph* graph, float threshold) {
    int num_nodes = (graph->number_of_nodes[0] << 8) | graph->number_of_nodes[1];
    int num_edges = (graph->number_of_edges[0] << 24) | (graph->number_of_edges[1] << 16) | (graph->number_of_edges[2] << 8) | graph->number_of_edges[3];
    for (int i = 0; i < num_nodes; i++) {
        for (int j = i + 1; j < num_nodes; j++) {
            float similarity = cosine_similarity(graph->nodes[i].features, graph->nodes[j].features, graph->nodes[i].num_features);
            if (similarity >= threshold) {
                // Créez une arête entre les nœuds i et j
                graph->edges[num_edges].src[0] = (i >> 8) & 0xFF;
                graph->edges[num_edges].src[1] = i & 0xFF;
                graph->edges[num_edges].dest[0] = (j >> 8) & 0xFF;
                graph->edges[num_edges].dest[1] = j & 0xFF;
                num_edges++;
            }
        }
    }
    // Mettre à jour number_of_edges (4 octets)
    graph->number_of_edges[0] = (num_edges >> 24) & 0xFF;
    graph->number_of_edges[1] = (num_edges >> 16) & 0xFF;
    graph->number_of_edges[2] = (num_edges >> 8) & 0xFF;
    graph->number_of_edges[3] = num_edges & 0xFF;
}

// ecriture dans les fichiers
void writeEdgesToFile(const char* filename, Graph* graph) {
    FILE* file = fopen(filename, "w");
    if (!file) {
        perror("Erreur lors de l'ouverture du fichier pour écrire les arêtes");
        return;
    }
    int num_edges = (graph->number_of_edges[0] << 24) | (graph->number_of_edges[1] << 16) | (graph->number_of_edges[2] << 8) | graph->number_of_edges[3];
    for (int i = 0; i < num_edges; i++) {
        int src = (graph->edges[i].src[0] << 8) | graph->edges[i].src[1];
        int dest = (graph->edges[i].dest[0] << 8) | graph->edges[i].dest[1];
        fprintf(file, "%d -> %d\n", src, dest);
    }
    fclose(file);
}

void freeGraph(Graph* graph) {
    int num_nodes = (graph->number_of_nodes[0] << 8) | graph->number_of_nodes[1];
    for (int i = 0; i < num_nodes; i++) {
        free(graph->nodes[i].features);
    }
    free(graph->nodes);
    free(graph->edges);
}


// Fonction exécutée par chaque thread avec optimisations
void* connect_nodes_thread(void* arg) {
    GraphThreadData* data = (GraphThreadData*)arg;
    
    // Buffer local pour stocker les arêtes avant de les ajouter au graphe principal
    Edge* local_edges = (Edge*)malloc(10000 * sizeof(Edge)); // Buffer local
    int local_edge_count = 0;
    int local_buffer_size = 10000;
    
    int startNode = (data->startNode[0] << 8) | data->startNode[1];
    int endNode = (data->endNode[0] << 8) | data->endNode[1];
    int num_nodes = (data->graph->number_of_nodes[0] << 8) | data->graph->number_of_nodes[1];
    // Utiliser un compteur global partagé pour les arêtes
    int num_edges = 0;
    for (int i = startNode; i < endNode; i++) {
        float* features_i = data->graph->nodes[i].features;
        int num_features = data->graph->nodes[i].num_features;
        
        for (int j = i + 1; j < num_nodes; j++) {
            float* features_j = data->graph->nodes[j].features;
            
            // Calcul optimisé de la similarité cosinus
            float dot_product = 0.0f;
            float norm_i = 0.0f;
            float norm_j = 0.0f;
            
            // Vectorisation manuelle pour améliorer les performances
            int k = 0;
            for (; k + 3 < num_features; k += 4) {
                float fi0 = features_i[k], fi1 = features_i[k+1], fi2 = features_i[k+2], fi3 = features_i[k+3];
                float fj0 = features_j[k], fj1 = features_j[k+1], fj2 = features_j[k+2], fj3 = features_j[k+3];
                
                dot_product += fi0*fj0 + fi1*fj1 + fi2*fj2 + fi3*fj3;
                norm_i += fi0*fi0 + fi1*fi1 + fi2*fi2 + fi3*fi3;
                norm_j += fj0*fj0 + fj1*fj1 + fj2*fj2 + fj3*fj3;
            }
            // Traitement des éléments restants
            for (; k < num_features; k++) {
                dot_product += features_i[k] * features_j[k];
                norm_i += features_i[k] * features_i[k];
                norm_j += features_j[k] * features_j[k];
            }
            
            float similarity = dot_product / (sqrtf(norm_i) * sqrtf(norm_j) + 1e-8f);
            
            if (similarity >= data->threshold) {
                // Ajouter au buffer local
                if (local_edge_count >= local_buffer_size) {
                    local_buffer_size *= 2;
                    local_edges = realloc(local_edges, local_buffer_size * sizeof(Edge));
                }
                // Conversion de i et j en node_id_t
                local_edges[local_edge_count].src[0] = (i >> 8) & 0xFF;
                local_edges[local_edge_count].src[1] = i & 0xFF;
                local_edges[local_edge_count].dest[0] = (j >> 8) & 0xFF;
                local_edges[local_edge_count].dest[1] = j & 0xFF;
                local_edge_count++;
            }
        }
    }
    
    // Ajout synchronisé des arêtes locales au graphe global
    if (local_edge_count > 0) {
        pthread_mutex_lock(data->edgeLock);
        // Récupérer le compteur global actuel
        int global_num_edges = (data->graph->number_of_edges[0] << 24) | (data->graph->number_of_edges[1] << 16) | (data->graph->number_of_edges[2] << 8) | data->graph->number_of_edges[3];
        int max_edges = num_nodes * num_nodes;
        for (int i = 0; i < local_edge_count; i++) {
            if (global_num_edges < max_edges) {
                data->graph->edges[global_num_edges] = local_edges[i];
                global_num_edges++;
            }
        }
        // Mettre à jour le compteur global
        data->graph->number_of_edges[0] = (global_num_edges >> 24) & 0xFF;
        data->graph->number_of_edges[1] = (global_num_edges >> 16) & 0xFF;
        data->graph->number_of_edges[2] = (global_num_edges >> 8) & 0xFF;
        data->graph->number_of_edges[3] = global_num_edges & 0xFF;
        pthread_mutex_unlock(data->edgeLock);
    }
    
    free(local_edges);
    pthread_exit(NULL);
}

// Fonction pour connecter les nœuds en parallèle
void connect_nodes_based_on_similarity_parallel(Graph* graph, float threshold) {
    pthread_t threads[NUM_THREADS];
    GraphThreadData threadData[NUM_THREADS];
    pthread_mutex_t edgeLock;

    pthread_mutex_init(&edgeLock, NULL);

    int num_nodes = (graph->number_of_nodes[0] << 8) | graph->number_of_nodes[1];
    int nodesPerThread = num_nodes / NUM_THREADS;

    for (int t = 0; t < NUM_THREADS; t++) {
        threadData[t].graph = graph;
        threadData[t].threshold = threshold;
        // Conversion des indices en node_id_t
        int start = t * nodesPerThread;
        int end = (t == NUM_THREADS - 1) ? num_nodes : (t + 1) * nodesPerThread;
        threadData[t].startNode[0] = (start >> 8) & 0xFF;
        threadData[t].startNode[1] = start & 0xFF;
        threadData[t].endNode[0] = (end >> 8) & 0xFF;
        threadData[t].endNode[1] = end & 0xFF;
        threadData[t].edgeLock = &edgeLock;

        pthread_create(&threads[t], NULL, connect_nodes_thread, (void*)&threadData[t]);
    }

    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(threads[t], NULL);
    }

    pthread_mutex_destroy(&edgeLock);
}


/**
 * Get current time in seconds
 */
double get_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec / 1000000.0;
}

/**
 * Detect CPU vendor (Intel, AMD, or unknown)
 */
int detect_cpu_vendor() {
    FILE *cpuinfo = fopen("/proc/cpuinfo", "r");
    if (cpuinfo == NULL) {
        return VENDOR_UNKNOWN;
    }
    
    char line[256];
    while (fgets(line, sizeof(line), cpuinfo)) {
        if (strncmp(line, "vendor_id", 9) == 0) {
            if (strstr(line, "GenuineIntel") != NULL) {
                fclose(cpuinfo);
                return VENDOR_INTEL;
            } else if (strstr(line, "AuthenticAMD") != NULL) {
                fclose(cpuinfo);
                return VENDOR_AMD;
            }
        }
    }
    
    fclose(cpuinfo);
    return VENDOR_UNKNOWN;
}

/**
 * Open MSR file for a specific core
 */
int open_msr(int core) {
    char msr_filename[BUFSIZ];
    int fd;
    
    sprintf(msr_filename, "/dev/cpu/%d/msr", core);
    fd = open(msr_filename, O_RDONLY);
    if (fd < 0) {
        if (errno == ENXIO) {
            fprintf(stderr, "open_msr: No CPU %d\n", core);
        } else if (errno == EIO) {
            fprintf(stderr, "open_msr: CPU %d doesn't support MSRs\n", core);
        } else if (errno == EACCES) {
            fprintf(stderr, "open_msr: Permission denied. Try running with sudo or:\n");
            fprintf(stderr, "sudo modprobe msr\n");
            fprintf(stderr, "sudo chmod o+rw /dev/cpu/*/msr\n");
        } else {
            perror("open_msr");
        }
    }
    
    return fd;
}

/**
 * Read MSR register
 */
int64_t read_msr(int fd, uint64_t which) {
    uint64_t data = 0;
    
    if (pread(fd, &data, sizeof(data), which) != sizeof(data)) {
        perror("read_msr");
        exit(EXIT_FAILURE);
    }
    
    return (int64_t)data;
}

/**
 * Get energy consumption for Intel CPUs using RAPL
 */
double get_energy_consumption_intel(int *cpu_model) {
    int fd;
    uint64_t value;
    double energy = 0.0;
    
    // Open MSR for CPU 0
    fd = open_msr(0);
    if (fd < 0) {
        fprintf(stderr, "Note: Unable to access RAPL energy counters. Run with sudo for energy measurements.\n");
        return 0.0; // Return 0 if MSR cannot be accessed
    }
    
    // Read the RAPL power unit
    value = read_msr(fd, MSR_RAPL_POWER_UNIT);
    double energy_units = pow(0.5, (double)((value >> 8) & 0x1F));
    
    // Read the energy status register
    value = read_msr(fd, MSR_PKG_ENERGY_STATUS);
    energy = (double)value * energy_units;
    
    // Close the MSR file
    close(fd);
    
    return energy;
}

/**
 * Get energy consumption for AMD CPUs
 * Note: This is a placeholder. AMD's implementation differs from Intel's RAPL.
 */
double get_energy_consumption_amd() {
    // On recent AMD processors (Zen architecture), AMD has implemented a similar
    // feature to Intel's RAPL called "Application Power Management" (APM)
    // To properly implement this, you would need to use specific MSR registers for AMD
    // This is a simplified example and would need to be expanded for real usage
    
    FILE *f = fopen("/sys/class/powercap/energy", "r");
    if (f == NULL) {
        // Check for newer AMD Zen processors with RAPL-like support
        f = fopen("/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj", "r");
        if (f == NULL) {
            return 0.0; // Return 0 if energy info cannot be accessed
        }
    }
    
    double energy = 0.0;
    if (fscanf(f, "%lf", &energy) != 1) {
        energy = 0.0;
    }
    fclose(f);
    
    // Convert microjoules to joules if needed
    return energy / 1000000.0;
}

/**
 * Wrapper for the perf_event_open system call
 */
long perf_event_open(struct perf_event_attr *hw_event, pid_t pid, int cpu, int group_fd, unsigned long flags) {
    return syscall(__NR_perf_event_open, hw_event, pid, cpu, group_fd, flags);
}

/**
 * Measure cache performance during the execution of a function
 */
CacheMetrics measure_cache_performance(void (*func)(void)) {
    CacheMetrics metrics = {0, 0, 0.0};
    struct perf_event_attr pe_cache_refs, pe_cache_misses;
    long long count_cache_refs, count_cache_misses;
    int fd_cache_refs, fd_cache_misses;
    
    // Setup cache references counter
    memset(&pe_cache_refs, 0, sizeof(struct perf_event_attr));
    pe_cache_refs.type = PERF_TYPE_HARDWARE;
    pe_cache_refs.size = sizeof(struct perf_event_attr);
    pe_cache_refs.config = PERF_COUNT_HW_CACHE_REFERENCES;
    pe_cache_refs.disabled = 1;
    pe_cache_refs.exclude_kernel = 1;
    pe_cache_refs.exclude_hv = 1;
    
    // Setup cache misses counter
    memset(&pe_cache_misses, 0, sizeof(struct perf_event_attr));
    pe_cache_misses.type = PERF_TYPE_HARDWARE;
    pe_cache_misses.size = sizeof(struct perf_event_attr);
    pe_cache_misses.config = PERF_COUNT_HW_CACHE_MISSES;
    pe_cache_misses.disabled = 1;
    pe_cache_misses.exclude_kernel = 1;
    pe_cache_misses.exclude_hv = 1;
    
    // Open perf events
    fd_cache_refs = perf_event_open(&pe_cache_refs, 0, -1, -1, 0);
    if (fd_cache_refs == -1) {
        fprintf(stderr, "Error opening cache references perf event: %s\n", strerror(errno));
        return metrics;
    }
    
    fd_cache_misses = perf_event_open(&pe_cache_misses, 0, -1, -1, 0);
    if (fd_cache_misses == -1) {
        fprintf(stderr, "Error opening cache misses perf event: %s\n", strerror(errno));
        close(fd_cache_refs);
        return metrics;
    }
    
    // Start counters
    ioctl(fd_cache_refs, PERF_EVENT_IOC_RESET, 0);
    ioctl(fd_cache_misses, PERF_EVENT_IOC_RESET, 0);
    ioctl(fd_cache_refs, PERF_EVENT_IOC_ENABLE, 0);
    ioctl(fd_cache_misses, PERF_EVENT_IOC_ENABLE, 0);
    
    // Execute the function
    if (func != NULL) {
        func();
    }
    
    // Stop counters
    ioctl(fd_cache_refs, PERF_EVENT_IOC_DISABLE, 0);
    ioctl(fd_cache_misses, PERF_EVENT_IOC_DISABLE, 0);
    
    // Read counter values
    read(fd_cache_refs, &count_cache_refs, sizeof(long long));
    read(fd_cache_misses, &count_cache_misses, sizeof(long long));
    
    // Close file descriptors
    close(fd_cache_refs);
    close(fd_cache_misses);
    
    // Calculate metrics
    metrics.cache_references = count_cache_refs;
    metrics.cache_misses = count_cache_misses;
    metrics.cache_miss_ratio = (count_cache_refs > 0) ? 
        ((double)count_cache_misses / (double)count_cache_refs) * 100.0 : 0.0;
    
    return metrics;
}


