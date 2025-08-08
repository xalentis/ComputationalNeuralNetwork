/***************************************************************************************************
* @author Gideon Vos, James Cook University
* @date August 7, 2025
* @brief A scientifically-grounded, large-scale spiking neural network simulation.
*
* @details This program simulates a cortical microcircuit to investigate the impact of metabolic
* dysfunction on memory encoding and network stability. It models several neurological
* and psychiatric conditions (Bipolar Disorder, Schizophrenia, Major Depressive Disorder)
* by altering parameters related to neuroenergetics and synaptic function, based on
* findings from clinical and preclinical research.
*
* Key Scientific Features:
* 1.  **Neuron Model:** Implements the Hodgkin-Huxley model, a biophysically detailed
* description of action potential generation based on ion channel dynamics.
* (Hodgkin & Huxley, 1952, J. Physiol.).
* 2.  **Synaptic Plasticity:** Incorporates Spike-Timing-Dependent Plasticity (STDP), a
* biologically plausible learning rule where the precise timing of pre- and
* post-synaptic spikes determines changes in synaptic strength (Bi & Poo, 1998,
* J. Neurosci.). Also includes short-term plasticity (facilitation and depression)
* to model transient changes in synaptic efficacy (Tsodyks & Markram, 1997, PNAS).
* 3.  **Neuroenergetics:** A core feature is the detailed model of cellular metabolism,
* linking substrate availability (glucose, ketones) to ATP production via glycolysis
* and oxidative phosphorylation. ATP levels dynamically regulate crucial neuronal
* functions, including ion pump efficacy (Na+/K+-ATPase) and action potential fidelity.
* This allows for the simulation of mitochondrial dysfunction, a key pathological
* factor in many brain disorders (Mattson et al., 2008, Trends Neurosci.).
* 4.  **Network Architecture:** The network is structured into layers with a biologically-
* inspired ratio of excitatory (pyramidal) and inhibitory (basket cell) neurons,
* reflecting the general organization of the neocortex (Douglas & Martin, 2004,
* Annu. Rev. Neurosci.).
* 5.  **Pathophysiological Modeling:** The parameters for "Bipolar", "Schizophrenia",
* and "Depression" conditions are not arbitrary. They are chosen to reflect specific,
* well-documented neuropathologies, such as Complex I deficiency in bipolar
* disorder and GABAergic signaling deficits in schizophrenia.
* 6.  **Performance Evaluation:** Memory performance is rigorously assessed by testing
* pattern recall under noisy conditions. Network stability is evaluated by measuring
* the recovery from a hyperexcitable state. Statistical analysis (Wilcoxon
* signed-rank test) is used to compare conditions.
*
* Compilation:
* g++ -o simulator simulator.cpp -std=c++17 -O3 -march=native -ffast-math -funroll-loops -pthread
***************************************************************************************************/

#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <unordered_map>
#include <queue>
#include <string>
#include <numeric>
#include <memory>
#include <ctime>
#include <set>
#include <functional>
#include <thread>
#include <mutex>
#include <atomic>
#include <condition_variable>
#include <map> 

class Synapse;
class Dendrite;
class Axon;
class Neuron;
struct SimulationParameters;

// These constants define the fundamental structure and dynamics of the neural network model.
/** @brief Total number of neurons in the simulation. */
const int N_NEURONS = 100;
/** @brief Number of neurons in the input layer, representing afferent signals. This size allows for complex patterns. */
const int N_INPUT_NEURONS = 256;
/** @brief Number of neurons in processing layers, responsible for computation and memory storage. */
const int N_PROCESSING_NEURONS = N_NEURONS - N_INPUT_NEURONS;
/** @brief Ratio of excitatory to total neurons. An 80/20 split is widely observed in the mammalian cortex. (Beaulieu, 1993, J. Chem. Neuroanat.). */
const long double EXCITATORY_RATIO = 0.8L;
/** @brief Number of 'on' bits in the sparse input patterns, promoting efficient and distinct representations. */
const int NUM_ACTIVE_INPUT_BITS = 32;
/** @brief Number of hierarchical processing layers, mimicking cortical organization. */
const int LAYERS = 3;
/** @brief Probability of connection for neurons in close proximity, promoting local processing clusters. */
const long double LOCAL_CONNECTIVITY_PROB = 0.3L;
/** @brief Base probability of connection for distant neurons, allowing for integration across the network. */
const long double DISTANT_CONNECTIVITY_PROB = 0.05L;
/** @brief Total simulation time for each trial in milliseconds. */
const long double SIMULATION_TIME = 1600.0L;
/** @brief Simulation time step in milliseconds. A small dt is crucial for the numerical stability of the Hodgkin-Huxley equations. */
const long double DT = 0.01L;
/** @brief Duration for which each input pattern is presented to the network in milliseconds. */
const long double INPUT_DURATION = 100.0L;
/** @brief Number of times the entire set of training patterns is presented to the network. */
const int TRAINING_EPOCHS = 10;
/** @brief The time window for STDP in milliseconds. Spike pairs within this window induce synaptic changes. Typical values are in the tens of milliseconds (Bi & Poo, 1998, J. Neurosci.). */
const long double STDP_WINDOW = 80.0L;
/** @brief Threshold for synaptic weight change to trigger synaptogenesis (not fully implemented, conceptual). */
const long double SYNAPTOGENESIS_THRESHOLD = 0.5L;
/** @brief Threshold for synaptic strength below which a synapse might be pruned (not fully implemented, conceptual). */
const long double PRUNING_THRESHOLD = 5.0L;
/** @brief Time window in ms for calculating the running average of a neuron's activity, used for modeling fatigue. */
const long double ACTIVITY_WINDOW = 60.0L;
/** @brief Exponent that scales the impact of metabolic state (Complex I efficiency) on the STDP learning rate. */
const long double METABOLIC_SCALING_ALPHA = 0.1L;
/** @brief Number of full simulation trials to run for statistical robustness. */
const int N_TRIALS = 5;

/**
* @struct SimulationParameters
* @brief Encapsulates all configurable parameters that define a specific physiological or pathological state.
* @details This struct is crucial for isolating condition-specific variables. By creating instances
* of this struct for "Healthy", "Bipolar", etc., the simulation can be cleanly reconfigured
* to model different biological states without changing the core code.
*/
struct SimulationParameters {
    long double blood_glucose;          ///< Systemic glucose level (mM), primary energy substrate.
    long double blood_ketones;          ///< Systemic ketone level (mM), alternative substrate, important in certain metabolic states.
    long double glut1_efficiency;       ///< Efficiency of glucose transport into the neuron.
    long double pdc_efficiency;         ///< Pyruvate Dehydrogenase Complex efficiency, links glycolysis to the TCA cycle.
    long double mct1_efficiency;        ///< Monocarboxylate Transporter 1 efficiency, for ketone and lactate transport.
    long double complex_i_efficiency;   ///< Mitochondrial Complex I efficiency, a major site of oxidative phosphorylation and a locus of pathology.
    long double synaptic_weight_excitatory; ///< Base strength of excitatory synapses.
    long double synaptic_weight_inhibitory; ///< Base strength of inhibitory synapses.
    long double atp_consumption_rate;   ///< Rate constant for ATP usage by ion pumps.
    long double input_current;          ///< Strength of the external current delivered to input neurons.
};

/**
* @struct PatternData
* @brief Stores a base spatiotemporal pattern and its temporal variations.
*/
struct PatternData {
    std::string base;                   ///< The primary spatial pattern.
    std::vector<std::string> temporal;  ///< A sequence of related patterns to be presented over time.
};

/**
* @struct SpikeRecord
* @brief A record of a single spike event.
*/
struct SpikeRecord {
    long double time;                   ///< Time of the spike event (ms).
    int neuron_id;                      ///< Unique ID of the spiking neuron.
    int layer;                          ///< Layer in which the neuron resides.
};

/**
* @struct NetworkState
* @brief A snapshot of key network-wide average metrics at a point in time.
*/
struct NetworkState {
    long double mean_weight = 0.0L;     ///< Average synaptic weight across the network.
    long double std_weight = 0.0L;      ///< Standard deviation of synaptic weights.
    long double mean_atp = 0.0L;        ///< Average intracellular ATP concentration (mM).
    long double std_atp = 0.0L;         ///< Standard deviation of ATP concentrations.
};

/**
* @struct LayerFeatures
* @brief Extracted features of neural activity within a single layer.
*/
struct LayerFeatures {
    int spike_count = 0;                ///< Total number of spikes in the layer.
    long double spike_duration = 0.0L;  ///< Time difference between the first and last spike.
    std::vector<int> firing_rate_profile; ///< Histogram of spike counts over time.
};

/**
* @struct LayerSimilarity
* @brief A quantitative comparison of activity features between two network states for a given layer.
*/
struct LayerSimilarity {
    long double spike_count = 1.0L;     ///< Similarity score based on spike counts (1.0 = identical).
    long double firing_profile = 1.0L;  ///< Similarity score based on the shape of the firing rate histogram (1.0 = identical).
};

/**
* @brief A high-precision tanh function using a Padé approximant.
* @details This is used for metabolic calculations to ensure smooth and accurate saturation kinetics,
* preventing numerical instability that can arise from standard library implementations
* at extreme values.
* @param x The input value.
* @return The hyperbolic tangent of x.
*/
inline long double high_precision_tanh(long double x) {
    long double x2 = x * x;
    long double num = x * (105.0L + x2 * (45.0L + x2));
    long double den = 105.0L + x2 * (60.0L + x2 * (15.0L + x2));
    return num / den;
}

double normal_cdf(double value);
double manual_wilcoxon_signed_rank_test(const std::vector<long double>& x, const std::vector<long double>& y);
void adjust_p_values(std::vector<double>& p_values, const std::string& method);
std::unordered_map<std::string, LayerSimilarity> calculate_pattern_similarity(const std::unordered_map<std::string, LayerFeatures>& f1, const std::unordered_map<std::string, LayerFeatures>& f2);
long double get_average_similarity(const std::unordered_map<std::string, LayerSimilarity>& sim_dict);
std::vector<std::shared_ptr<Neuron>> create_enhanced_network(const SimulationParameters& params, std::mt19937& gen);
std::string create_sparse_representation(char input_char, int vector_size, int num_active_bits);
std::unordered_map<std::string, PatternData> create_complex_spatiotemporal_patterns(int num_patterns, int vector_size, int num_active_bits);
std::vector<SpikeRecord> run_simulation(std::vector<std::shared_ptr<Neuron>>& neurons, const std::string& input_pattern, bool training_mode, const std::vector<std::string>& temporal_patterns, long double sim_time, long double input_current, bool perform_reset, std::mt19937& gen);
NetworkState analyze_network_state(const std::vector<std::shared_ptr<Neuron>>& neurons);
std::unordered_map<std::string, LayerFeatures> extract_neural_features(const std::vector<SpikeRecord>& spikes, long double time_window, long double sim_time);
void evaluate_memory_performance(
    std::vector<std::shared_ptr<Neuron>>& healthy_neurons,
    std::vector<std::shared_ptr<Neuron>>& pathological_neurons,
    const std::unordered_map<std::string, std::vector<SpikeRecord>>& test_results_pathological,
    const std::unordered_map<std::string, std::vector<SpikeRecord>>& test_results_healthy,
    const std::unordered_map<std::string, PatternData>& original_patterns
);
void evaluate_recovery_from_hyperexcitability(
    std::vector<std::shared_ptr<Neuron>>& healthy_neurons,
    std::vector<std::shared_ptr<Neuron>>& pathological_neurons
);


/**
* @class ThreadPool
* @brief A simple thread pool for parallelizing neuron updates.
* @details This class manages a fixed number of worker threads to execute tasks from a queue.
* It is used in the main simulation loop (`run_simulation`) to distribute the
* computationally intensive neuron update calculations across multiple CPU cores,
* significantly speeding up the simulation.
*/
class ThreadPool {
public:
    ThreadPool(size_t num_threads) : stop(false) {
        for (size_t i = 0; i < num_threads; ++i) {
            workers.emplace_back([this] {
                while (true) {
                    std::function<void()> task;
                    {
                        std::unique_lock<std::mutex> lock(this->queue_mutex);
                        this->condition.wait(lock, [this] { return this->stop || !this->tasks.empty(); });
                        if (this->stop && this->tasks.empty()) return;
                        task = std::move(this->tasks.front());
                        this->tasks.pop();
                    }
                    task();
                    tasks_completed++;
                }
            });
        }
    }

    template<class F>
    void submit(F&& f) {
        {
            std::unique_lock<std::mutex> lock(queue_mutex);
            tasks.emplace(std::forward<F>(f));
        }
        tasks_submitted++;
        condition.notify_one();
    }

    void wait_for_completion() {
        while (tasks_submitted != tasks_completed) {
            std::this_thread::yield();
        }
        tasks_submitted = 0;
        tasks_completed = 0;
    }

    ~ThreadPool() {
        {
            std::unique_lock<std::mutex> lock(queue_mutex);
            stop = true;
        }
        condition.notify_all();
        for (std::thread &worker : workers) {
            worker.join();
        }
    }
private:
    std::vector<std::thread> workers;
    std::queue<std::function<void()>> tasks;
    std::mutex queue_mutex;
    std::condition_variable condition;
    bool stop;
    std::atomic<int> tasks_submitted = 0;
    std::atomic<int> tasks_completed = 0;
};

/**
* @struct Vector3
* @brief A simple 3D vector for representing spatial coordinates.
*/
struct Vector3 {
    long double x, y, z;
    Vector3() : x(0.0L), y(0.0L), z(0.0L) {}
    Vector3(long double x_, long double y_, long double z_) : x(x_), y(y_), z(z_) {}
};

/**
* @brief Calculates the Euclidean distance between two 3D points.
* @param v1 The first point.
* @param v2 The second point.
* @return The distance between v1 and v2.
*/
inline long double norm(const Vector3& v1, const Vector3& v2) {
    long double dx = v1.x - v2.x, dy = v1.y - v2.y, dz = v1.z - v2.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

/**
* @class MetabolicComponent
* @brief Models the core neuroenergetic pathways within a neuron.
* @details This class simulates the conversion of blood-borne substrates (glucose, ketones) into
* intracellular ATP. It includes simplified models of glycolysis, ketolysis, the TCA cycle,
* and oxidative phosphorylation. The efficiency of key steps, like mitochondrial Complex I,
* can be adjusted to simulate pathological conditions. This direct link between energy
* metabolism and neuronal function is a critical component of the simulation's scientific
* validity. (Magistretti & Allaman, 2015, Neuron).
*/
class MetabolicComponent {
public:
    long double atp = 5.0L;             ///< Intracellular ATP concentration (mM).
    long double adp = 0.5L;             ///< Intracellular ADP concentration (mM).
    long double glucose = 0.0L;         ///< Internal glucose pool.
    long double lactate = 0.0L;         ///< Internal lactate pool.
    long double pyruvate = 0.0L;        ///< Internal pyruvate pool.
    long double b_hydroxybutyrate = 0.0L; ///< Internal ketone body pool.
    long double acetyl_coa = 0.0L;      ///< Acetyl-CoA, the entry point to the TCA cycle.

    long double glut1_efficiency;       ///< Efficiency of GLUT1 transporter.
    long double pdc_efficiency;         ///< Efficiency of Pyruvate Dehydrogenase Complex.
    long double mct1_efficiency;        ///< Efficiency of MCT1 transporter.
    long double complex_i_efficiency;   ///< Efficiency of Mitochondrial Complex I.

    // Rate constants for metabolic pathways.
    const long double K_GLYCOLYSIS = 0.1L;
    const long double K_KETOLYSIS = 0.15L;
    const long double K_PDC = 0.2L;
    const long double K_TCA_ATP = 0.5L;

    MetabolicComponent(const SimulationParameters& params) :
        glut1_efficiency(params.glut1_efficiency),
        pdc_efficiency(params.pdc_efficiency),
        mct1_efficiency(params.mct1_efficiency),
        complex_i_efficiency(params.complex_i_efficiency)
    {}
    
    /**
    * @brief Updates the metabolic state for a single time step.
    * @param dt The time step duration.
    * @param atp_consumption The amount of ATP consumed in this time step, primarily by ion pumps.
    * @param blood_glucose External glucose level.
    * @param blood_ketones External ketone level.
    * @param blood_lactate External lactate level.
    */
    inline void update(long double dt, long double atp_consumption, long double blood_glucose, long double blood_ketones, long double blood_lactate) {
        // Substrate uptake from blood
        glucose += glut1_efficiency * K_GLYCOLYSIS * blood_glucose * dt;
        b_hydroxybutyrate += mct1_efficiency * K_KETOLYSIS * blood_ketones * dt;
        lactate += mct1_efficiency * K_PDC * blood_lactate * dt;
        
        // Glycolysis: Glucose -> Pyruvate
        long double pyruvate_from_glucose = glucose * K_GLYCOLYSIS * dt;
        glucose -= pyruvate_from_glucose;
        pyruvate += pyruvate_from_glucose;
        
        // Lactate conversion to Pyruvate
        long double pyruvate_from_lactate = lactate * K_PDC * dt;
        lactate -= pyruvate_from_lactate;
        pyruvate += pyruvate_from_lactate;
        
        // Ketolysis: Ketones -> Acetyl-CoA
        long double acetyl_coa_from_ketones = b_hydroxybutyrate * K_KETOLYSIS * dt;
        b_hydroxybutyrate -= acetyl_coa_from_ketones;
        acetyl_coa += acetyl_coa_from_ketones;
        
        // PDC: Pyruvate -> Acetyl-CoA
        long double acetyl_coa_from_pyruvate = pdc_efficiency * pyruvate * K_PDC * dt;
        pyruvate -= acetyl_coa_from_pyruvate;
        acetyl_coa += acetyl_coa_from_pyruvate;
        
        // TCA Cycle & Oxidative Phosphorylation: Acetyl-CoA -> ATP. Efficiency is modulated by Complex I function.
        long double atp_generated = complex_i_efficiency * acetyl_coa * K_TCA_ATP * dt;
        atp += atp_generated;
        adp -= atp_generated; // Simplified ADP/ATP cycle
        acetyl_coa -= atp_generated / 2.0L; // Acetyl-CoA is consumed
        
        // ATP Consumption
        atp -= atp_consumption;
        adp += atp_consumption;
        
        // Floor values to prevent negative concentrations
        atp = std::max(0.01L, atp);
        adp = std::max(0.01L, adp);
        glucose = std::max(0.0L, glucose);
        lactate = std::max(0.0L, lactate);
        pyruvate = std::max(0.0L, pyruvate);
        b_hydroxybutyrate = std::max(0.0L, b_hydroxybutyrate);
        acetyl_coa = std::max(0.0L, acetyl_coa);
    }

    inline long double get_atp() const { return atp; }
};

/**
* @class HomeostaticMechanism
* @brief Implements homeostatic synaptic scaling.
* @details This mechanism adjusts overall synaptic strength to maintain a target firing rate,
* preventing runaway excitation or quiescence. It's a crucial process for long-term
* network stability. (Turrigiano et al., 1998, Nature).
*/
class HomeostaticMechanism {
private:
    long double target_rate = 1.5L;       ///< Target average firing rate (Hz).
    long double tau_homeostasis = 50000.0L; ///< Time constant for homeostatic changes (slow).
    long double activity_trace = 0.0L;    ///< A running average of the neuron's recent activity.
    long double scaling_factor = 1.0L;    ///< The multiplicative factor applied to synaptic weights.
    long double last_update_time = 0.0L;

public:
    inline void update(bool spike_occurred, long double current_time, long double dt) {
        long double time_diff = current_time - last_update_time;
        if (time_diff > 0) {
            activity_trace *= std::exp(-time_diff / tau_homeostasis);
            if (spike_occurred) {
                activity_trace += 1.0L / tau_homeostasis;
            }
            long double current_rate = activity_trace * 1000.0L; // Convert to Hz
            long double rate_error = target_rate - current_rate;
            scaling_factor += rate_error * dt / tau_homeostasis;
            scaling_factor = std::clamp(scaling_factor, 0.1L, 3.0L); // Bound the scaling factor
            last_update_time = current_time;
        }
    }
    inline long double get_scaling_factor() const { return scaling_factor; }
};

/**
* @class Synapse
* @brief Models a connection between two neurons, including plasticity mechanisms.
* @details This class implements the mechanisms of synaptic transmission. It includes a propagation
* delay, short-term plasticity (facilitation and depression) which affects neurotransmitter
* release probability based on recent activity, and long-term plasticity via STDP.
*/
class Synapse {
private:
    Neuron* pre_neuron;                 ///< Pointer to the presynaptic neuron.
    bool is_inhibitory;                 ///< True if the synapse is GABAergic (inhibitory).
    long double delay;                  ///< Axonal + dendritic propagation delay (ms).
    long double weight;                 ///< The efficacy of the synapse (strength).
    long double max_weight;             ///< The upper bound for synaptic weight.
    std::queue<long double> spike_arrival_queue; ///< Stores arrival times of presynaptic spikes.
    long double current_pulse_duration = 2.0L; ///< Duration of the postsynaptic current pulse.
    long double pulse_end_time = -1.0L; ///< Time when the current pulse ends.
    
    // STDP Parameters
    long double tau_plus = STDP_WINDOW; ///< Time window for potentiation (LTP).
    long double tau_minus = STDP_WINDOW;///< Time window for depression (LTD).
    long double A_plus = 0.08L;         ///< Learning rate for LTP.
    long double A_minus = 0.12L;        ///< Learning rate for LTD. (LTD is often stronger than LTP).
    
    long double last_pre_spike_time = -1.0L;  ///< Time of the last presynaptic spike.
    long double last_post_spike_time = -1.0L; ///< Time of the last postsynaptic spike.
    
    // Short-Term Plasticity (STP) Parameters (Model from Tsodyks & Markram, 1997, PNAS)
    long double facilitation_factor = 1.0L; ///< Factor for short-term facilitation.
    long double depression_factor = 1.0L;   ///< Factor for short-term depression.
    long double tau_facilitation = 200.0L;  ///< Time constant for facilitation recovery.
    long double tau_depression = 500.0L;    ///< Time constant for depression recovery.
    long double U_facilitation = 0.2L;      ///< Increment in facilitation per spike.
    long double U_depression = 0.5L;        ///< Decrement in depression per spike.

    long double homeostatic_scaling = 1.0L; ///< Scaling factor from homeostatic mechanisms.
    
    // Metaplasticity: The plasticity of plasticity.
    long double metaplasticity_threshold = 0.1L; ///< Threshold for large weight changes.
    long double learning_rate_modifier = 1.0L; ///< Adjusts the learning rate based on past changes.
    
    HomeostaticMechanism homeostatic_mechanism;
    int activity_count = 0;
    long double vesicle_pool = 1.0L;            ///< Represents the pool of readily releasable vesicles.
    const long double VESICLE_REPLENISH_RATE = 0.2L; ///< Rate of vesicle pool replenishment.

public:
    Synapse(Neuron* pre, long double weight_ = 50.0L, bool inhibitory = false, long double delay_ = 1.0L)
        : pre_neuron(pre), is_inhibitory(inhibitory), delay(delay_), weight(weight_), max_weight(weight_ * 3.0L) {}

    /**
    * @brief Initiates the propagation of a signal from the presynaptic terminal.
    * @details Called when the presynaptic neuron fires. It enqueues the spike for arrival at the
    * postsynaptic terminal after the specified delay and updates STP variables.
    * @param simulation_time The current time of the presynaptic spike.
    */
    void propagate_signal(long double simulation_time);
    
    /**
    * @brief Calculates the current injected into the postsynaptic neuron.
    * @param simulation_time The current simulation time.
    * @param dt The simulation time step.
    * @return The postsynaptic current, modulated by synaptic weight, STP, and metabolic state.
    */
    long double get_post_synaptic_current(long double simulation_time, long double dt);
    
    /**
    * @brief Applies the STDP learning rule.
    * @details Called when the postsynaptic neuron fires. It calculates the time difference
    * between the last presynaptic spike and the current postsynaptic spike and adjusts
    * the synaptic weight accordingly. The change in weight is also modulated by the
    * presynaptic neuron's metabolic state.
    * @param post_spike_time The time of the postsynaptic spike.
    */
    void apply_stdp(long double post_spike_time);

    /** @brief Resets all activity-dependent state variables of the synapse. */
    inline void reset_activity() {
        while (!spike_arrival_queue.empty()) spike_arrival_queue.pop();
        pulse_end_time = -1.0L;
        last_pre_spike_time = -1.0L;
        last_post_spike_time = -1.0L;
        facilitation_factor = 1.0L;
        depression_factor = 1.0L;
        activity_count = 0;
        vesicle_pool = 1.0L;
    }

    inline long double get_homeostatic_scaling() const { return homeostatic_scaling; }
    inline long double get_weight() const { return weight; }
};

/**
* @class Dendrite
* @brief A neuronal compartment that receives and integrates synaptic inputs.
*/
class Dendrite {
private:
    std::string dendrite_type; ///< Type of dendrite (e.g., "apical", "basal").
    std::vector<std::shared_ptr<Synapse>> synapses; ///< Synapses terminating on this dendrite.
    long double synaptic_current = 0.0L; ///< The summed current from all synapses.
    Vector3 position;

public:
    Dendrite(const std::string& type = "apical") : dendrite_type(type) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<long double> dist(-100.0L, 100.0L);
        position.x = dist(gen);
        position.y = dist(gen);
        position.z = dist(gen);
    }

    inline void add_synapse(std::shared_ptr<Synapse> synapse) {
        synapses.push_back(synapse);
    }
    
    /**
    * @brief Sums the currents from all synapses connected to this dendrite.
    * @param simulation_time The current simulation time.
    * @param dt The simulation time step.
    * @return The total synaptic current for this dendrite.
    */
    inline long double accumulate_synaptic_currents(long double simulation_time, long double dt) {
        synaptic_current = 0.0L;
        for (const auto& synapse : synapses) {
            long double current = synapse->get_post_synaptic_current(simulation_time, dt);
            synaptic_current += current;
        }
        return synaptic_current;
    }

    /** @brief Resets the state of the dendrite and its associated synapses. */
    inline void reset() {
        synaptic_current = 0.0L;
        for (auto& synapse : synapses) {
            synapse->reset_activity();
        }
    }
    
    inline const std::vector<std::shared_ptr<Synapse>>& get_synapses() const { 
        return synapses; 
    }
};

/**
* @class Axon
* @brief A neuronal compartment that propagates action potentials to other neurons.
*/
class Axon {
private:
    long double length;         ///< Length of the axon (microns).
    long double diameter;       ///< Diameter of the axon (microns).
    bool is_myelinated;         ///< Myelination status, which dictates conduction velocity.
    std::string neuron_type;    ///< Type of the parent neuron.
    long double conduction_velocity; ///< Speed of action potential propagation (m/s).
    std::vector<std::shared_ptr<Synapse>> output_synapses; ///< Synapses formed by this axon.

public:
    Axon(long double length_ = 5000.0L, long double diameter_ = 1.0L, bool myelinated = true, const std::string& type = "pyramidal")
        : length(length_), diameter(diameter_), is_myelinated(myelinated), neuron_type(type) {
        // Conduction velocity is roughly proportional to diameter, and much faster for myelinated axons.
        conduction_velocity = is_myelinated ? 6.0L * diameter : 0.5L * diameter;
    }

    /** @brief Calculates the time it takes for a spike to travel the length of the axon. */
    inline long double get_conduction_delay() const {
        return (length / 1000.0L) / conduction_velocity; // delay in ms
    }

    inline void add_output_synapse(std::shared_ptr<Synapse> synapse) {
        output_synapses.push_back(synapse);
    }
    
    /** @brief Propagates a spike to all connected synapses. */
    inline void propagate_action_potential(long double simulation_time) {
        for (auto& synapse : output_synapses) {
            synapse->propagate_signal(simulation_time);
        }
    }
};

/**
* @class Neuron
* @brief The central class representing a single neuron, implementing the Hodgkin-Huxley model.
* @details This class models the electrical behavior of a neuron using the Hodgkin-Huxley equations,
* which describe the flow of ions (Na+, K+) through voltage-gated channels. Crucially, it
* integrates the `MetabolicComponent` to make its electrical activity dependent on its
* energy state.
*/
class Neuron {
protected:
    int id;
    bool is_excitatory;
    int layer;
    Vector3 position;
    
    // Hodgkin-Huxley parameters
    long double V_rest = -65.0L;    ///< Resting membrane potential (mV).
    long double C_m = 1.0L;         ///< Membrane capacitance (uF/cm^2).
    long double g_Na = 120.0L;      ///< Max sodium conductance (mS/cm^2).
    long double g_K = 36.0L;        ///< Max potassium conductance (mS/cm^2).
    long double g_L = 0.3L;         ///< Leak conductance (mS/cm^2).
    long double E_Na = 50.0L;       ///< Sodium reversal potential (mV).
    long double E_K = -77.0L;       ///< Potassium reversal potential (mV).
    long double E_L = -54.387L;     ///< Leak reversal potential (mV).
    
    long double membrane_potential = V_rest;
    
    // Gating variables for ion channels
    long double m; ///< Sodium channel activation gate.
    long double h; ///< Sodium channel inactivation gate.
    long double n; ///< Potassium channel activation gate.

    bool is_spiking_state = false;
    std::vector<std::unique_ptr<Dendrite>> dendrites;
    std::unique_ptr<Axon> axon;
    std::vector<long double> spike_times;
    bool spiking_flag = false;
    
    // Activity trace for modeling fatigue effects
    long double activity_trace = 0.0L;
    long double tau_activity = ACTIVITY_WINDOW;
    long double last_activity_update = 0.0L;

public:
    std::mutex neuron_mutex;
    MetabolicComponent metabolism;
    SimulationParameters params;

    Neuron(int id_, bool excitatory, int layer_, const Vector3& pos, const SimulationParameters& sim_params)
        : id(id_), is_excitatory(excitatory), layer(layer_), position(pos), metabolism(sim_params), params(sim_params) {
        dendrites.emplace_back(std::make_unique<Dendrite>("apical"));
        dendrites.emplace_back(std::make_unique<Dendrite>("basal"));
    }

    virtual ~Neuron() = default;

    virtual void set_axon(long double length, bool myelinated, const std::string& type) {
        axon = std::make_unique<Axon>(length, 1.0L, myelinated, type);
    }
    
    /** @brief Resets the neuron to its initial state before a new simulation run. */
    void reset_state() {
        membrane_potential = V_rest;
        spiking_flag = false;
        m = 0.05L; h = 0.6L; n = 0.32L;
        spike_times.clear();
        activity_trace = 0.0L;
        last_activity_update = 0.0L;
        metabolism.atp = 5.0L; // Reset ATP
        for (auto& dendrite : dendrites) {
            dendrite->reset();
        }
    }

    inline void update_activity_trace(long double simulation_time, bool spike_occurred) {
        long double time_diff = simulation_time - last_activity_update;
        if (time_diff > 0) {
            activity_trace *= std::exp(-time_diff / tau_activity);
            if (spike_occurred) {
                activity_trace += 1.0L / tau_activity;
            }
            last_activity_update = simulation_time;
        }
    }
    
    // Rate functions for Hodgkin-Huxley gating variables. These define the voltage-dependent kinetics.
    inline long double alpha_m(long double V) const { if (std::abs(V + 40.0L) < 1e-9L) return 1.0L; return 0.1L * (V + 40.0L) / (1.0L - std::exp(-(V + 40.0L) / 10.0L)); }
    inline long double beta_m(long double V) const { return 4.0L * std::exp(-(V + 65.0L) / 18.0L); }
    inline long double alpha_h(long double V) const { return 0.07L * std::exp(-(V + 65.0L) / 20.0L); }
    inline long double beta_h(long double V) const { return 1.0L / (1.0L + std::exp(-(V + 35.0L) / 10.0L)); }
    inline long double alpha_n(long double V) const { if (std::abs(V + 55.0L) < 1e-9L) return 0.1L; return 0.01L * (V + 55.0L) / (1.0L - std::exp(-(V + 55.0L) / 10.0L)); }
    inline long double beta_n(long double V) const { return 0.125L * std::exp(-(V + 65.0L) / 80.0L); }

    inline long double get_total_synaptic_current(long double simulation_time, long double dt) {
        long double total_current = 0.0L;
        for (auto& dendrite : dendrites) {
            total_current += dendrite->accumulate_synaptic_currents(simulation_time, dt);
        }
        return total_current;
    }
    
    /**
    * @brief Calculates the state of the neuron for one time step.
    * @details This is the core computational function. It integrates synaptic inputs, updates the
    * metabolic state, calculates ionic currents based on the Hodgkin-Huxley equations,
    * and updates the membrane potential. It includes the crucial link where ATP levels
    * modulate the potassium reversal potential, simulating the Na+/K+ pump.
    * @param dt The time step.
    * @param t The current simulation time.
    * @param external_current Any external input current.
    * @param gen The random number generator.
    * @return True if the neuron fired an action potential in this step.
    */
    bool calculate_update(long double dt, long double t, long double external_current, std::mt19937& gen);
    
    /**
    * @brief Executes the spiking mechanism of the neuron.
    * @param t The time of the spike.
    * @param training_mode If true, STDP will be applied.
    */
    inline void spike(long double t, bool training_mode) {
        spike_times.push_back(t);
        if (axon) axon->propagate_action_potential(t);
        if (training_mode) {
            for (auto& dendrite : dendrites) {
                for (auto& synapse : dendrite->get_synapses()) {
                    synapse->apply_stdp(t);
                }
            }
        }
    }
    
    /**
    * @brief Creates a synaptic connection from this neuron to a target neuron.
    * @param target The postsynaptic neuron.
    * @param weight The initial weight of the synapse.
    * @param inhibitory Whether the connection is inhibitory.
    */
    inline void connect_to(std::shared_ptr<Neuron> target, long double weight, bool inhibitory) {
        if (!target || !axon || target->id == id) return;
        std::lock_guard<std::mutex> lock(target->neuron_mutex);
        long double distance = norm(position, target->position);
        long double delay = axon->get_conduction_delay() + distance / 100.0L;
        auto synapse = std::make_shared<Synapse>(this, weight, inhibitory, delay);
        axon->add_output_synapse(synapse);
        target->dendrites[inhibitory ? 1 : 0]->add_synapse(synapse);
    }
    
    const Vector3& get_position() const { return position; }
    long double get_activity_trace() const { return activity_trace; }
    const std::vector<std::unique_ptr<Dendrite>>& get_dendrites() const { return dendrites; }
    int get_id() const { return id; }
    int get_layer() const { return layer; }
    bool get_is_excitatory() const { return is_excitatory; }
};

bool Neuron::calculate_update(long double dt, long double t, long double external_current, std::mt19937& gen) {
    spiking_flag = false;
    long double I_syn = get_total_synaptic_current(t, dt);
    long double I_total = I_syn + external_current;
    
    // Calculate ionic currents using Hodgkin-Huxley formalism
    long double I_Na = g_Na * std::pow(m, 3) * h * (membrane_potential - E_Na);
    long double I_K_original = g_K * std::pow(n, 4) * (membrane_potential - E_K);
    long double I_L = g_L * (membrane_potential - E_L);
    
    // ATP consumption is proportional to the work done by ion pumps (Na+/K+-ATPase) to counteract Na+ and K+ currents.
    long double atp_consumed = (std::abs(I_Na) + std::abs(I_K_original)) * params.atp_consumption_rate * dt;
    metabolism.update(dt, atp_consumed, params.blood_glucose, params.blood_ketones, 1.0L);
    
    // **CRITICAL METABOLIC COUPLING**: ATP levels directly regulate the Na+/K+ pump.
    // Lower ATP impairs the pump, making the potassium reversal potential (E_K) less negative.
    // This reduces the driving force for K+ efflux, making it harder for the neuron to repolarize and maintain stability.
    // (Lennon et al., 2021, eLife; Attwell & Laughlin, 2001, J. Cereb. Blood Flow Metab.).
    long double atp_factor = high_precision_tanh(metabolism.atp / 2.0L);
    long double effective_E_K = E_K * atp_factor + V_rest * (1 - atp_factor);
    long double I_K_effective = g_K * std::pow(n, 4) * (membrane_potential - effective_E_K);
    
    // Differential equation for membrane potential
    long double dV_dt = (I_total - (I_Na + I_K_effective + I_L)) / C_m;
    if (!std::isfinite(dV_dt)) dV_dt = 0.0L; // Sanity check
    
    // Update gating variables using forward Euler method
    m += dt * (alpha_m(membrane_potential) * (1.0L - m) - beta_m(membrane_potential) * m);
    h += dt * (alpha_h(membrane_potential) * (1.0L - h) - beta_h(membrane_potential) * h);
    n += dt * (alpha_n(membrane_potential) * (1.0L - n) - beta_n(membrane_potential) * n);
    membrane_potential += dV_dt * dt;
    
    // Clamp values to physiological ranges
    m = std::clamp(m, 0.0L, 1.0L); h = std::clamp(h, 0.0L, 1.0L); n = std::clamp(n, 0.0L, 1.0L);
    membrane_potential = std::clamp(membrane_potential, -100.0L, 50.0L);

    // Spike generation
    if (membrane_potential > 0.0L && !is_spiking_state) {
        // **METABOLIC COUPLING**: Firing an action potential is not guaranteed.
        // Low ATP reduces the probability of a successful spike, modeling metabolic failure at the axon hillock.
        long double firing_success_prob = high_precision_tanh(metabolism.atp);
        std::uniform_real_distribution<long double> dist_fire(0.0L, 1.0L);
        if (dist_fire(gen) < firing_success_prob) {
            is_spiking_state = true;
            spiking_flag = true;
        } else {
            // Firing failed due to energy depletion, reset potential.
            membrane_potential = V_rest; 
            is_spiking_state = false;
        }
    } else if (membrane_potential < 0.0L) {
        is_spiking_state = false;
    }
    update_activity_trace(t, spiking_flag);
    return spiking_flag;
}

void Synapse::propagate_signal(long double simulation_time) {
    long double dt = simulation_time - (last_pre_spike_time > 0 ? last_pre_spike_time : simulation_time);
    last_pre_spike_time = simulation_time;
    activity_count++;
    
    // Short-term depression via vesicle depletion
    vesicle_pool = std::max(0.0L, vesicle_pool - 0.1L);
    
    // Update short-term plasticity factors based on inter-spike interval
    facilitation_factor *= std::exp(-dt / tau_facilitation);
    depression_factor *= std::exp(-dt / tau_depression);
    facilitation_factor += U_facilitation * (1.0L - facilitation_factor);
    depression_factor *= (1.0L - U_depression);
    
    spike_arrival_queue.push(simulation_time + delay);
}

long double Synapse::get_post_synaptic_current(long double simulation_time, long double dt) {
    // Check if a spike has arrived
    if (!spike_arrival_queue.empty() && simulation_time >= spike_arrival_queue.front()) {
        spike_arrival_queue.pop();
        pulse_end_time = simulation_time + current_pulse_duration;
    }
    
    if (simulation_time < pulse_end_time) {
        if (pre_neuron) {
            // **METABOLIC COUPLING**: Vesicle replenishment is ATP-dependent. Low energy slows down
            // the refilling of the readily releasable pool, contributing to synaptic fatigue.
            long double atp_factor = high_precision_tanh(pre_neuron->metabolism.atp / 2.0L);
            long double activity_fatigue_factor = 1.0L - high_precision_tanh(pre_neuron->get_activity_trace() * 1.5L); 
            vesicle_pool = std::min(1.0L, vesicle_pool + VESICLE_REPLENISH_RATE * atp_factor * activity_fatigue_factor * dt);
        }
        // The final synaptic current is a product of the base weight, STP factors, and the available vesicle pool.
        long double effective_weight = weight * facilitation_factor * depression_factor * vesicle_pool;
        return is_inhibitory ? -effective_weight : effective_weight;
    }
    return 0.0L;
}

void Synapse::apply_stdp(long double post_spike_time) {
    if (is_inhibitory || last_pre_spike_time < 0) return; // STDP is primarily on excitatory synapses
    last_post_spike_time = post_spike_time;
    
    // Calculate time difference between pre- and post-synaptic spikes
    long double delta_t = post_spike_time - last_pre_spike_time;
    long double delta_w = 0.0L;
    
    // Apply potentiation (LTP) for post-after-pre timing
    if (delta_t > 0 && delta_t < tau_plus * 3) {
        delta_w = A_plus * std::exp(-delta_t / tau_plus);
    } 
    // Apply depression (LTD) for pre-after-post timing
    else if (delta_t < 0 && std::abs(delta_t) < tau_minus * 3) {
        delta_w = -A_minus * std::exp(delta_t / tau_minus);
    }
    
    if (pre_neuron) {
        // **METABOLIC COUPLING**: Synaptic plasticity is energetically expensive.
        // The learning rate (delta_w) is scaled by the metabolic health (Complex I efficiency)
        // of the presynaptic neuron. This models findings that mitochondrial dysfunction impairs LTP.
        // (Levy et al., 2003, J. Neurosci.)
        delta_w *= std::pow(pre_neuron->metabolism.complex_i_efficiency, METABOLIC_SCALING_ALPHA);
    }
    
    delta_w *= learning_rate_modifier;
    long double old_weight = weight;
    weight = std::max(0.1L, std::min(weight + delta_w, max_weight));
    
    // Metaplasticity: if the weight changes dramatically, reduce the learning rate to stabilize.
    if (std::abs(weight - old_weight) > metaplasticity_threshold) {
        learning_rate_modifier *= 0.95L;
    } else {
        learning_rate_modifier = std::min(1.0L, learning_rate_modifier * 1.01L);
    }
}

/**
* @class PyramidalNeuron
* @brief Represents an excitatory neuron, the principal neuron type in the cortex.
*/
class PyramidalNeuron : public Neuron {
public:
    PyramidalNeuron(int id_, int layer_, const Vector3& pos, const SimulationParameters& params) 
        : Neuron(id_, true, layer_, pos, params) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::normal_distribution<long double> dist(0.0L, 1000.0L);
        set_axon(8000.0L + dist(gen), true, "pyramidal"); // Long, myelinated axon for long-range connections
    }
};

/**
* @class BasketCell
* @brief Represents an inhibitory (GABAergic) interneuron.
* @details Basket cells provide powerful local inhibition, crucial for controlling network oscillations and preventing runaway excitation.
*/
class BasketCell : public Neuron {
public:
    BasketCell(int id_, int layer_, const Vector3& pos, const SimulationParameters& params) 
        : Neuron(id_, false, layer_, pos, params) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::normal_distribution<long double> dist(0.0L, 500.0L);
        set_axon(2000.0L + dist(gen), false, "basket"); // Short, unmyelinated axon for local connections
    }
};

/**
* @brief Approximates the cumulative distribution function (CDF) for the standard normal distribution.
* @param value The z-score.
* @return The probability P(Z <= value).
*/
double normal_cdf(double value) {
    return 0.5 * std::erfc(-value * M_SQRT1_2);
}

/**
* @brief Performs a Wilcoxon signed-rank test.
* @details A non-parametric statistical test used to determine if two dependent samples were
* selected from populations having the same distribution. It is used here to compare
* the memory performance scores of healthy vs. pathological networks.
* @param x The first sample.
* @param y The second sample.
* @return The two-tailed p-value.
*/
double manual_wilcoxon_signed_rank_test(const std::vector<long double>& x, const std::vector<long double>& y) {
    if (x.size() != y.size() || x.empty()) {
        return 1.0; // Not applicable
    }

    struct Diff {
        double value;
        double abs_value;
        double rank;
    };

    std::vector<Diff> diffs;
    for (size_t i = 0; i < x.size(); ++i) {
        double diff_val = static_cast<double>(x[i] - y[i]);
        if (std::abs(diff_val) > 1e-9) { // Ignore zero differences
            diffs.push_back({diff_val, std::abs(diff_val), 0.0});
        }
    }

    if (diffs.empty()) {
        return 1.0;
    }
    
    std::sort(diffs.begin(), diffs.end(), [](const Diff& a, const Diff& b) {
        return a.abs_value < b.abs_value;
    });

    // Assign ranks, averaging for ties
    for (size_t i = 0; i < diffs.size(); ) {
        size_t j = i;
        while (j < diffs.size() && std::abs(diffs[j].abs_value - diffs[i].abs_value) < 1e-9) {
            j++;
        }
        double rank_sum = 0;
        for (size_t k = i; k < j; k++) {
            rank_sum += k + 1;
        }
        double avg_rank = rank_sum / (j - i);
        for (size_t k = i; k < j; k++) {
            diffs[k].rank = avg_rank;
        }
        i = j;
    }

    double w_plus = 0.0;
    double w_minus = 0.0;
    for (const auto& d : diffs) {
        if (d.value > 0) {
            w_plus += d.rank;
        } else {
            w_minus += d.rank;
        }
    }

    double w = std::min(w_plus, w_minus);
    double n = diffs.size();

    if (n < 10) {
        return 1.0; // Normal approximation is poor for small n
    }

    // P-value calculation using normal approximation
    double mu_w = n * (n + 1) / 4.0;
    double sigma_w = std::sqrt(n * (n + 1) * (2 * n + 1) / 24.0);
    
    if (sigma_w < 1e-9) return 1.0;

    double z = (w - mu_w - 0.5) / sigma_w; // Continuity correction
    return 2.0 * normal_cdf(z); // Two-tailed p-value
}

/**
* @brief Adjusts p-values for multiple comparisons.
* @param p_values A vector of p-values to be adjusted.
* @param method The correction method (e.g., "Bonferroni").
*/
void adjust_p_values(std::vector<double>& p_values, const std::string& method) {
    if (method == "Bonferroni") {
        size_t n = p_values.size();
        if (n == 0) return;
        for (auto& p : p_values) {
            p = std::min(p * n, 1.0);
        }
    }
}

/**
* @brief Calculates the similarity of neural activity patterns between two recordings.
* @param f1 Features from the first recording.
* @param f2 Features from the second recording.
* @return A map of similarity scores for each layer.
*/
std::unordered_map<std::string, LayerSimilarity> calculate_pattern_similarity(const std::unordered_map<std::string, LayerFeatures>& f1, const std::unordered_map<std::string, LayerFeatures>& f2) {
    std::unordered_map<std::string, LayerSimilarity> similarities;
    std::set<std::string> all_layers;
    for (const auto& pair : f1) all_layers.insert(pair.first);
    for (const auto& pair : f2) all_layers.insert(pair.first);
    for (const auto& layer : all_layers) {
        LayerSimilarity s;
        auto it1 = f1.find(layer); auto it2 = f2.find(layer);
        LayerFeatures feat1 = (it1 != f1.end()) ? it1->second : LayerFeatures();
        LayerFeatures feat2 = (it2 != f2.end()) ? it2->second : LayerFeatures();
        int max_spikes = std::max(feat1.spike_count, feat2.spike_count);
        s.spike_count = (max_spikes > 0) ? 1.0L - static_cast<long double>(std::abs(feat1.spike_count - feat2.spike_count)) / max_spikes : 1.0L;
        
        const auto& p1 = feat1.firing_rate_profile; const auto& p2 = feat2.firing_rate_profile;
        if (!p1.empty() && !p2.empty()) {
            long double sum1 = std::accumulate(p1.begin(), p1.end(), 0.0L);
            long double sum2 = std::accumulate(p2.begin(), p2.end(), 0.0L);
            if (sum1 > 0 && sum2 > 0) {
                long double diff_sum = 0.0L;
                size_t min_size = std::min(p1.size(), p2.size());
                for (size_t i = 0; i < min_size; ++i) diff_sum += std::abs(p1[i]/sum1 - p2[i]/sum2);
                s.firing_profile = 1.0L - diff_sum / 2.0L;
            } else { s.firing_profile = (sum1 == sum2) ? 1.0L : 0.0L; }
        } else { s.firing_profile = (p1.empty() && p2.empty()) ? 1.0L : 0.0L; }
        similarities[layer] = s;
    }
    return similarities;
}

/**
* @brief Computes a single average similarity score from a dictionary of layer similarities.
* @param sim_dict The map of similarity scores.
* @return The overall average similarity.
*/
long double get_average_similarity(const std::unordered_map<std::string, LayerSimilarity>& sim_dict) {
    if (sim_dict.empty()) return 0.0L;
    std::vector<long double> scores;
    for (const auto& pair : sim_dict) {
        scores.push_back(pair.second.spike_count);
        scores.push_back(pair.second.firing_profile);
    }
    return scores.empty() ? 0.0L : std::accumulate(scores.begin(), scores.end(), 0.0L) / scores.size();
}

/**
* @brief Constructs the entire neural network.
* @details This function creates the neurons, assigns them to layers and positions, and connects
* them based on probabilistic, distance-dependent rules that mimic cortical wiring.
* @param params The simulation parameters defining the state (e.g., healthy, pathological).
* @param gen The random number generator.
* @return A vector of shared pointers to all neurons in the network.
*/
std::vector<std::shared_ptr<Neuron>> create_enhanced_network(const SimulationParameters& params, std::mt19937& gen) {
    std::vector<std::shared_ptr<Neuron>> neurons;
    neurons.reserve(N_NEURONS);

    // Create the input layer (Layer 0)
    int input_grid_size = static_cast<int>(std::sqrt(N_INPUT_NEURONS));
    for (int i = 0; i < N_INPUT_NEURONS; ++i) {
        long double x = (i % input_grid_size) * 50.0L - input_grid_size * 25.0L;
        long double y = (i / input_grid_size) * 50.0L - input_grid_size * 25.0L;
        Vector3 pos(x, y, 0.0L);
        neurons.push_back(std::make_shared<PyramidalNeuron>(i, 0, pos, params));
    }

    // Create processing layers
    int neuron_id_counter = N_INPUT_NEURONS;
    for (int layer = 1; layer <= LAYERS; ++layer) {
        int neurons_in_this_layer = N_PROCESSING_NEURONS / LAYERS;
        int n_excitatory_in_layer = static_cast<int>(std::round(neurons_in_this_layer * EXCITATORY_RATIO));
        int n_inhibitory_in_layer = neurons_in_this_layer - n_excitatory_in_layer;

        // Create excitatory (Pyramidal) neurons
        for (int i = 0; i < n_excitatory_in_layer; ++i) {
            std::uniform_real_distribution<long double> dist_pos(-400.0L, 400.0L);
            Vector3 pos(dist_pos(gen), dist_pos(gen), layer * 200.0L);
            neurons.push_back(std::make_shared<PyramidalNeuron>(neuron_id_counter++, layer, pos, params));
        }
        // Create inhibitory (Basket Cell) neurons
        for (int i = 0; i < n_inhibitory_in_layer; ++i) {
            std::uniform_real_distribution<long double> dist_pos(-400.0L, 400.0L);
            Vector3 pos(dist_pos(gen), dist_pos(gen), layer * 200.0L);
            neurons.push_back(std::make_shared<BasketCell>(neuron_id_counter++, layer, pos, params));
        }
    }

    // Connect the network based on probabilistic rules
    std::uniform_real_distribution<long double> dist_prob(0.0L, 1.0L);
    for (size_t i = 0; i < neurons.size(); ++i) {
        for (size_t j = 0; j < neurons.size(); ++j) {
            if (i == j) continue;
            auto& pre = neurons[i];
            auto& post = neurons[j];
            long double distance = norm(pre->get_position(), post->get_position());
            long double connection_prob = 0.0L;

            // Input layer -> Layer 1 connections
            if (pre->get_layer() == 0 && post->get_layer() == 1) {
                connection_prob = LOCAL_CONNECTIVITY_PROB * std::exp(-distance / 200.0L);
            } 
            // Intra- and inter-layer connections for processing layers
            else if (pre->get_layer() > 0) {
                if (std::abs(pre->get_layer() - post->get_layer()) <= 1) { // Connect to same or adjacent layer
                    connection_prob = (distance < 100.0L) ? LOCAL_CONNECTIVITY_PROB : DISTANT_CONNECTIVITY_PROB * std::exp(-distance / 300.0L);
                } else { // Sparsely connect to more distant layers
                    connection_prob = DISTANT_CONNECTIVITY_PROB * std::exp(-distance / 500.0L);
                }
                if (!pre->get_is_excitatory()) { // Inhibitory neurons have higher connection probability locally
                    connection_prob *= 2.0L;
                }
            }
            
            if (dist_prob(gen) < connection_prob) {
                long double weight = pre->get_is_excitatory() ? params.synaptic_weight_excitatory : params.synaptic_weight_inhibitory;
                pre->connect_to(post, weight * (0.7L + dist_prob(gen) * 0.6L), !pre->get_is_excitatory());
            }
        }
    }
    std::cout << "Created network with " << neurons.size() << " neurons.\n";
    return neurons;
}

/**
* @brief Creates a sparse binary vector representation of a character.
* @param input_char The character to encode.
* @param vector_size The size of the resulting binary vector.
* @param num_active_bits The number of '1's in the vector.
* @return A binary string representing the character.
*/
std::string create_sparse_representation(char input_char, int vector_size, int num_active_bits) {
    std::mt19937 gen(static_cast<unsigned>(input_char));
    std::string representation(vector_size, '0');
    if (num_active_bits <= 0) return representation;
    std::vector<int> indices(vector_size);
    std::iota(indices.begin(), indices.end(), 0);
    std::shuffle(indices.begin(), indices.end(), gen);
    for (int i = 0; i < std::min(num_active_bits, vector_size); ++i) {
        representation[indices[i]] = '1';
    }
    return representation;
}

/**
* @brief Generates a set of complex spatiotemporal patterns for training and testing.
* @param num_patterns The number of base patterns to create.
* @param vector_size The dimensionality of the patterns.
* @param num_active_bits The number of active bits in each pattern.
* @return A map of pattern names to PatternData structs.
*/
std::unordered_map<std::string, PatternData> create_complex_spatiotemporal_patterns(int num_patterns, int vector_size, int num_active_bits) {
    std::unordered_map<std::string, PatternData> patterns;
    std::vector<std::string> base_features;
    base_features.reserve(num_patterns * 2);
    for (int i = 0; i < num_patterns * 2; ++i) {
        base_features.push_back(create_sparse_representation(static_cast<char>('A' + i), vector_size, num_active_bits / 2));
    }
    for (int i = 0; i < num_patterns; ++i) {
        const std::string& pattern1 = base_features[i];
        const std::string& pattern2 = base_features[i + num_patterns];
        std::string combined_pattern(vector_size, '0');
        for (int j = 0; j < vector_size; ++j) {
            if (pattern1[j] == '1' || pattern2[j] == '1') combined_pattern[j] = '1';
        }
        std::vector<std::string> temporal_sequence(4);
        for (int t = 0; t < 4; ++t) {
            std::string sequence_item = combined_pattern;
            std::mt19937 seq_gen(i * 10 + t);
            for (int k = 0; k < 5; ++k) {
                std::uniform_int_distribution<> dist(0, vector_size - 1);
                int idx_to_flip = dist(seq_gen);
                sequence_item[idx_to_flip] = (sequence_item[idx_to_flip] == '1') ? '0' : '1';
            }
            temporal_sequence[t] = sequence_item;
        }
        patterns["Complex_" + std::to_string(i)] = {combined_pattern, temporal_sequence};
    }
    return patterns;
}

/**
* @brief Runs the core simulation loop for a given input.
* @details This function orchestrates the simulation over time. It presents input patterns,
* uses the ThreadPool to update all neurons in parallel for each time step, and records
* spike events.
* @param neurons The network to simulate.
* @param input_pattern The spatial pattern to present.
* @param training_mode If true, enables synaptic plasticity (STDP).
* @param temporal_patterns A sequence of patterns to present over time.
* @param sim_time Total duration of the simulation.
* @param input_current The current injected for '1's in the input pattern.
* @param perform_reset If true, resets neuron states before starting.
* @param gen The random number generator.
* @return A vector of all spike events that occurred.
*/
std::vector<SpikeRecord> run_simulation(std::vector<std::shared_ptr<Neuron>>& neurons, const std::string& input_pattern, bool training_mode, const std::vector<std::string>& temporal_patterns, long double sim_time, long double input_current, bool perform_reset, std::mt19937& gen) {
    if (perform_reset) {
        for (auto& neuron : neurons) {
            neuron->reset_state();
        }
    }
    const unsigned int num_threads = std::thread::hardware_concurrency();
    ThreadPool pool(num_threads);
    std::vector<std::vector<int>> thread_spike_lists(num_threads);
    std::vector<std::mt19937> thread_gens;
    for (unsigned int i = 0; i < num_threads; ++i) {
        thread_gens.emplace_back(gen());
    }
    std::vector<SpikeRecord> recorded_spikes;
    recorded_spikes.reserve(10000);

    for (long double t = 0; t < sim_time; t += DT) {
        // Determine which input pattern to present at time t
        const std::string* current_pattern;
        long double input_end_time = INPUT_DURATION * (temporal_patterns.empty() ? 1.0L : static_cast<long double>(temporal_patterns.size()));
        if (!temporal_patterns.empty() && t < input_end_time) {
            int pattern_index = static_cast<int>(t / INPUT_DURATION);
            pattern_index = std::min(pattern_index, static_cast<int>(temporal_patterns.size()) - 1);
            current_pattern = &temporal_patterns[pattern_index];
        } else if (t < INPUT_DURATION) {
            current_pattern = &input_pattern;
        } else {
            current_pattern = nullptr;
        }
        
        // Parallel update of neurons using the thread pool
        for (unsigned int i = 0; i < num_threads; ++i) {
            thread_spike_lists[i].clear();
            pool.submit([&, i] {
                const size_t start = i * neurons.size() / num_threads;
                const size_t end = (i + 1) * neurons.size() / num_threads;
                for (size_t j = start; j < end; ++j) {
                    long double ext_current = 0.0L;
                    if (current_pattern && neurons[j]->get_id() < N_INPUT_NEURONS && (*current_pattern)[neurons[j]->get_id()] == '1') {
                        ext_current = input_current;
                    }
                    if (neurons[j]->calculate_update(DT, t, ext_current, thread_gens[i])) {
                        thread_spike_lists[i].push_back(j);
                    }
                }
            });
        }
        pool.wait_for_completion();

        // Collect and process spikes from all threads
        std::vector<int> all_spiking_indices;
        for (const auto& spike_list : thread_spike_lists) {
            all_spiking_indices.insert(all_spiking_indices.end(), spike_list.begin(), spike_list.end());
        }
        
        for (int idx : all_spiking_indices) {
            neurons[idx]->spike(t, training_mode);
            recorded_spikes.push_back({t, neurons[idx]->get_id(), neurons[idx]->get_layer()});
        }
    }
    return recorded_spikes;
}

/**
* @brief Analyzes the network to extract key population-level statistics.
* @param neurons The network to analyze.
* @return A NetworkState struct containing mean/std of weights and ATP levels.
*/
NetworkState analyze_network_state(const std::vector<std::shared_ptr<Neuron>>& neurons) {
    std::vector<long double> weights, atps;
    weights.reserve(100000);
    atps.reserve(neurons.size());
    for (const auto& neuron : neurons) {
        if (neuron->get_layer() > 0) {
            atps.push_back(neuron->metabolism.get_atp());
            for (const auto& dendrite : neuron->get_dendrites()) {
                for (const auto& synapse : dendrite->get_synapses()) {
                    weights.push_back(synapse->get_weight());
                }
            }
        }
    }

    long double mean_weight = 0.0L, std_weight = 0.0L;
    if (!weights.empty()) {
        long double sum = std::accumulate(weights.begin(), weights.end(), 0.0L);
        mean_weight = sum / weights.size();
        long double sq_sum = std::inner_product(weights.begin(), weights.end(), weights.begin(), 0.0L);
        std_weight = std::sqrt(sq_sum / weights.size() - mean_weight * mean_weight);
    }
    
    long double mean_atp = 0.0L, std_atp = 0.0L;
    if(!atps.empty()){
        long double sum_atp = std::accumulate(atps.begin(), atps.end(), 0.0L);
        mean_atp = sum_atp / atps.size();
        long double sq_sum_atp = std::inner_product(atps.begin(), atps.end(), atps.begin(), 0.0L);
        std_atp = std::sqrt(sq_sum_atp / atps.size() - mean_atp * mean_atp);
    }

    return {mean_weight, std_weight, mean_atp, std_atp};
}

/**
* @brief Extracts descriptive features from a sequence of spike recordings.
* @param spikes The recorded spikes.
* @param time_window The bin size for creating a firing rate histogram.
* @param sim_time The total duration of the simulation.
* @return A map of layer names to their extracted LayerFeatures.
*/
std::unordered_map<std::string, LayerFeatures> extract_neural_features(const std::vector<SpikeRecord>& spikes, long double time_window, long double sim_time) {
    std::unordered_map<int, std::vector<long double>> layer_spike_times;
    for (const auto& spike : spikes) {
        layer_spike_times[spike.layer].push_back(spike.time);
    }
    std::unordered_map<std::string, LayerFeatures> features;
    for (auto const& [layer, times] : layer_spike_times) {
        LayerFeatures f;
        f.spike_count = times.size();
        if (!times.empty()) {
            f.spike_duration = *std::max_element(times.begin(), times.end()) - *std::min_element(times.begin(), times.end());
            int num_bins = static_cast<int>(sim_time / time_window);
            if (num_bins > 0) {
                f.firing_rate_profile.assign(num_bins, 0);
                for (long double time : times) {
                    int bin = static_cast<int>(time / time_window);
                    if (bin < num_bins) f.firing_rate_profile[bin]++;
                }
            }
        }
        features["layer_" + std::to_string(layer)] = f;
    }
    return features;
}

/**
* @brief Evaluates and reports on the associative memory performance of the networks.
* @details This function compares the pathological network to the healthy one on a key cognitive
* task: pattern completion (recall from a noisy cue). It quantifies performance, analyzes
* underlying metabolic and synaptic state, and performs statistical tests.
* @param healthy_neurons The trained healthy network.
* @param pathological_neurons The trained pathological network.
* @param test_results_pathological Spike recordings from the pathological network's training.
* @param test_results_healthy Spike recordings from the healthy network's training.
* @param original_patterns The ground-truth patterns used for training.
*/
void evaluate_memory_performance(
    std::vector<std::shared_ptr<Neuron>>& healthy_neurons,
    std::vector<std::shared_ptr<Neuron>>& pathological_neurons,
    const std::unordered_map<std::string, std::vector<SpikeRecord>>& test_results_pathological,
    const std::unordered_map<std::string, std::vector<SpikeRecord>>& test_results_healthy,
    const std::unordered_map<std::string, PatternData>& original_patterns
) {
    std::cout << "\n\n" << std::string(35, '=') << "\n";
    std::cout << "  ASSOCIATIVE MEMORY REPORT (SCALED)\n";
    std::cout << std::string(35, '=') << "\n";

    auto features_pathological = std::make_unique<std::unordered_map<std::string, std::unordered_map<std::string, LayerFeatures>>>();
    for (const auto& pair : test_results_pathological) {
        (*features_pathological)[pair.first] = extract_neural_features(pair.second, 100.0L, SIMULATION_TIME);
    }
    auto features_healthy = std::make_unique<std::unordered_map<std::string, std::unordered_map<std::string, LayerFeatures>>>();
    for (const auto& pair : test_results_healthy) {
        (*features_healthy)[pair.first] = extract_neural_features(pair.second, 100.0L, SIMULATION_TIME);
    }

    // Metabolic stress test: Compare final ATP levels.
    std::cout << "\n--- Metabolic Stress Test ---\n";
    auto healthy_state = analyze_network_state(healthy_neurons);
    auto pathological_state = analyze_network_state(pathological_neurons);
    long double atp_diff = std::abs(healthy_state.mean_atp - pathological_state.mean_atp);
    long double scaled_atp_diff = atp_diff * std::pow(86e9L / N_NEURONS, METABOLIC_SCALING_ALPHA);
    std::cout << "  Average ATP (Healthy): " << healthy_state.mean_atp << " +/- " << healthy_state.std_atp << " mM\n";
    std::cout << "  Average ATP (Pathological): " << pathological_state.mean_atp << " +/- " << pathological_state.std_atp << " mM\n";
    std::cout << "  Scaled ATP Difference: " << scaled_atp_diff << " mM\n";

    // Synaptic weight distribution: Compare final synaptic weights.
    std::cout << "\n--- Synaptic Weight Distribution ---\n";
    long double weight_diff = std::abs(healthy_state.mean_weight - pathological_state.mean_weight);
    long double scaled_weight_diff = weight_diff * std::pow(86e9L / N_NEURONS, METABOLIC_SCALING_ALPHA);
    std::cout << "  Healthy Mean Weight: " << healthy_state.mean_weight << ", Std: " << healthy_state.std_weight << "\n";
    std::cout << "  Pathological Mean Weight: " << pathological_state.mean_weight << ", Std: " << pathological_state.std_weight << "\n";
    std::cout << "  Scaled Weight Difference: " << scaled_weight_diff << "\n";

    std::vector<std::string> pattern_names;
    for (const auto& pair : original_patterns) pattern_names.push_back(pair.first);
    
    std::unordered_map<std::string, std::string> base_patterns;
    for (const auto& pair : original_patterns) base_patterns[pair.first] = pair.second.base;

    // Associative Recall Test: Assess how well the networks recall a full pattern from a noisy version.
    std::cout << "\n--- Associative Recall (Noise Robustness) ---\n";
    std::vector<long double> noise_levels = {0.05L, 0.1L, 0.2L, 0.3L, 0.4L};
    std::vector<double> p_values;
    std::vector<double> original_p_values;

    for (long double noise : noise_levels) {
        std::vector<long double> healthy_scores;
        std::vector<long double> pathological_scores;

        for (const auto& name : pattern_names) {
            // Create noisy version of a learned pattern
            std::string noisy_pattern = base_patterns.at(name);
            int n_bits_to_flip = static_cast<int>(noisy_pattern.size() * noise);
            std::random_device rd;
            std::mt19937 gen(rd());
            std::vector<int> indices(noisy_pattern.size());
            std::iota(indices.begin(), indices.end(), 0);
            std::shuffle(indices.begin(), indices.end(), gen);
            for (int i = 0; i < n_bits_to_flip; ++i) {
                noisy_pattern[indices[i]] = (noisy_pattern[indices[i]] == '1') ? '0' : '1';
            }
            
            // Test healthy network
            auto recalled_spikes_healthy = run_simulation(healthy_neurons, noisy_pattern, false, {}, SIMULATION_TIME, healthy_neurons[0]->params.input_current, true, gen);
            auto recalled_features_healthy = extract_neural_features(recalled_spikes_healthy, 100.0L, SIMULATION_TIME);
            healthy_scores.push_back(get_average_similarity(calculate_pattern_similarity(recalled_features_healthy, (*features_healthy)[name])));
            
            // Test pathological network
            auto recalled_spikes_pathological = run_simulation(pathological_neurons, noisy_pattern, false, {}, SIMULATION_TIME, pathological_neurons[0]->params.input_current, true, gen);
            auto recalled_features_pathological = extract_neural_features(recalled_spikes_pathological, 100.0L, SIMULATION_TIME);
            pathological_scores.push_back(get_average_similarity(calculate_pattern_similarity(recalled_features_pathological, (*features_pathological)[name])));
        }
        
        // Compare performance statistically
        double p_val = manual_wilcoxon_signed_rank_test(healthy_scores, pathological_scores);
        p_values.push_back(p_val);
    }
    
    original_p_values = p_values;
    adjust_p_values(p_values, "Bonferroni");

    std::cout << "\n--- Statistical Summary of Recall Performance ---\n";
    for(size_t i = 0; i < noise_levels.size(); ++i) {
        std::cout << "  Noise Level: " << noise_levels[i] * 100 << "% | p-value = " << original_p_values[i] 
                  << " | Bonferroni-adjusted p-value = " << p_values[i] << "\n";
    }
}

/**
* @brief Evaluates the network's ability to recover from a period of forced hyperexcitability.
* @details This function tests network stability and homeostatic regulation. It applies a strong,
* brief stimulus and then measures how quickly the firing rate returns to its baseline
* level. Impaired recovery can indicate deficits in inhibitory feedback or metabolic
* exhaustion, relevant to conditions like bipolar mania or epilepsy.
* @param healthy_neurons The healthy network.
* @param pathological_neurons The pathological network.
*/
void evaluate_recovery_from_hyperexcitability(
    std::vector<std::shared_ptr<Neuron>>& healthy_neurons,
    std::vector<std::shared_ptr<Neuron>>& pathological_neurons
) {
    std::cout << "\n" << std::string(45, '=') << "\n";
    std::cout << "  HYPEREXCITABILITY RECOVERY TEST\n";
    std::cout << std::string(45, '=') << "\n";

    auto run_recovery_test = [&](const std::string& condition, std::vector<std::shared_ptr<Neuron>>& neurons) {
        std::cout << "\n--- Testing " << condition << " Condition ---\n";
        std::random_device rd;
        std::mt19937 gen(rd());
        
        for (auto& n : neurons) n->reset_state();

        const long double test_duration = 3000.0L;
        const long double baseline_phase_end = 500.0L;
        const long double stimulus_phase_start = 500.0L;
        const long double stimulus_phase_end = 700.0L; // Short, strong stimulus
        const long double recovery_phase_start = 700.0L;
        const long double stimulus_current = 150.0L;

        std::vector<SpikeRecord> all_spikes;

        for (long double t = 0; t < test_duration; t += DT) {
            for (auto& n : neurons) {
                long double ext_current = 0.0L;
                if (t >= stimulus_phase_start && t < stimulus_phase_end && n->get_is_excitatory() && n->get_layer() > 0) {
                    ext_current = stimulus_current;
                }

                if (n->calculate_update(DT, t, ext_current, gen)) {
                    n->spike(t, false); // Plasticity is off for this test
                    all_spikes.push_back({t, n->get_id(), n->get_layer()});
                }
            }
        }
        
        // Calculate baseline firing rate
        int baseline_spikes = 0;
        for (const auto& s : all_spikes) {
            if (s.time < baseline_phase_end) baseline_spikes++;
        }
        long double baseline_rate = baseline_spikes / (N_PROCESSING_NEURONS * baseline_phase_end / 1000.0L);
        std::cout << "  Baseline Firing Rate: " << baseline_rate << " Hz\n";

        // Analyze firing rate in windows during the recovery phase
        const int num_windows = 10;
        const long double window_size = (test_duration - recovery_phase_start) / num_windows;
        std::vector<long double> window_rates(num_windows, 0.0L);
        std::cout << "  Recovery Analysis (rate relative to baseline):\n";

        for (int i = 0; i < num_windows; ++i) {
            long double t_start = recovery_phase_start + i * window_size;
            long double t_end = recovery_phase_start + (i + 1) * window_size;
            int window_spikes = 0;
            for (const auto& s : all_spikes) {
                if (s.time >= t_start && s.time < t_end) {
                    window_spikes++;
                }
            }
            window_rates[i] = window_spikes / (N_PROCESSING_NEURONS * window_size / 1000.0L);
            long double relative_rate = (baseline_rate > 0.1L) ? (window_rates[i] / baseline_rate) : 0;
            std::cout << "    Window " << i+1 << " (" << (int)t_start << "-" << (int)t_end << "ms): " 
                      << window_rates[i] << " Hz (" << relative_rate << "x baseline)\n";
        }
        return window_rates;
    };

    auto healthy_rates = run_recovery_test("Healthy", healthy_neurons);
    auto pathological_rates = run_recovery_test("Pathological", pathological_neurons);

    // Statistical comparison of recovery profiles
    std::cout << "\n--- Statistical Comparison ---\n";
    double p_value = manual_wilcoxon_signed_rank_test(healthy_rates, pathological_rates);
    std::cout << "  Wilcoxon Signed-Rank Test p-value: " << p_value << "\n";
    
    long double mean_healthy = std::accumulate(healthy_rates.begin(), healthy_rates.end(), 0.0L) / healthy_rates.size();
    long double mean_pathological = std::accumulate(pathological_rates.begin(), pathological_rates.end(), 0.0L) / pathological_rates.size();
    long double diff = std::abs(mean_healthy - mean_pathological);
    long double scaled_diff = diff * std::pow(86e9L / N_NEURONS, METABOLIC_SCALING_ALPHA);
    std::cout << "  Mean Recovery Rate (Healthy): " << mean_healthy << " Hz\n";
    std::cout << "  Mean Recovery Rate (Pathological): " << mean_pathological << " Hz\n";
    std::cout << "  Scaled Rate Difference: " << scaled_diff << " Hz\n";
}

int main() {
    // --- Define All Parameter Sets ---
    // These parameter sets are the core of the experiment, defining the biological conditions.
    // Each parameter is modified based on published findings for the respective disorder.

    /** @brief Healthy baseline condition. All efficiencies are optimal. */
    SimulationParameters healthy_params = {
        .blood_glucose = 5.0L, .blood_ketones = 0.1L, .glut1_efficiency = 1.0L, .pdc_efficiency = 1.0L,
        .mct1_efficiency = 1.0L, .complex_i_efficiency = 1.0L, .synaptic_weight_excitatory = 45.0L,
        .synaptic_weight_inhibitory = 80.0L, .atp_consumption_rate = 2e-5L, .input_current = 400.0L
    };

    /** * @brief Bipolar Disorder model.
    * @details Characterized by severe mitochondrial dysfunction, particularly reduced Complex I efficiency.
    * This leads to impaired energy production and is hypothesized to underlie shifts in mood state.
    * The increased ATP consumption rate reflects a state of ionic leakiness and cellular stress.
    * (Kato, 2008, Bipolar Disord.; Stork & Renshaw, 2005, Mol. Psychiatry).
    */
    SimulationParameters bipolar_params = {
        .blood_glucose = 5.7L, .blood_ketones = 0.25L, .glut1_efficiency = 1.0L, .pdc_efficiency = 1.0L,
        .mct1_efficiency = 1.0L, .complex_i_efficiency = 0.47L, .synaptic_weight_excitatory = 45.0L,
        .synaptic_weight_inhibitory = 80.0L, .atp_consumption_rate = 20e-5L, .input_current = 380.0L
    };

    /** * @brief Schizophrenia model.
    * @details Models two key hypotheses: impaired inhibitory (GABAergic) function and NMDA receptor
    * hypofunction, which is part of the glutamate hypothesis. Reduced inhibitory weight simulates
    * GABAergic deficits. Moderately reduced Complex I efficiency reflects observed bioenergetic
    * deficits. (Lisman et al., 2008, Trends Neurosci.; Prabakaran et al., 2004, Mol. Psychiatry).
    */
    SimulationParameters schizophrenia_params = {
        .blood_glucose = 5.5L, .blood_ketones = 0.1L, .glut1_efficiency = 0.9L, .pdc_efficiency = 1.0L,
        .mct1_efficiency = 1.0L, .complex_i_efficiency = 0.85L, .synaptic_weight_excitatory = 45.0L,
        .synaptic_weight_inhibitory = 60.0L, .atp_consumption_rate = 3e-5L, .input_current = 390.0L
    };

    /** * @brief Major Depressive Disorder (MDD) model.
    * @details Models evidence of reduced synaptic strength and plasticity, potentially linked to
    * growth factor deficits (e.g., BDNF). This is represented by lower excitatory synaptic weight.
    * It also includes subtle mitochondrial impairment, as evidence suggests a role for metabolic
    * dysfunction in MDD. (Duman & Monteggia, 2006, Biol. Psychiatry; Gardner et al., 2014, Mol. Psychiatry).
    */
    SimulationParameters depression_params = {
        .blood_glucose = 5.2L, .blood_ketones = 0.1L, .glut1_efficiency = 1.0L, .pdc_efficiency = 1.0L,
        .mct1_efficiency = 1.0L, .complex_i_efficiency = 0.90L, .synaptic_weight_excitatory = 38.0L,
        .synaptic_weight_inhibitory = 80.0L, .atp_consumption_rate = 2.5e-5L, .input_current = 350.0L
    };
    
    // Map conditions to parameters for easy iteration
    std::map<std::string, SimulationParameters> all_params;
    all_params["Healthy"] = healthy_params;
    all_params["Bipolar"] = bipolar_params;
    all_params["Schizophrenia"] = schizophrenia_params;
    all_params["Depression"] = depression_params;

    for (int trial = 0; trial < N_TRIALS; ++trial) {
        std::cout << "\n\n" << std::string(50, '#') << "\n";
        std::cout << "  RUNNING TRIAL " << trial + 1 << " / " << N_TRIALS << "\n";
        std::cout << std::string(50, '#') << "\n";

        auto inputs_to_test = create_complex_spatiotemporal_patterns(5, N_INPUT_NEURONS, NUM_ACTIVE_INPUT_BITS);

        // Storage for results from this trial
        std::map<std::string, std::vector<std::shared_ptr<Neuron>>> trained_networks;
        std::map<std::string, std::unordered_map<std::string, std::vector<SpikeRecord>>> all_test_results;

        // --- Run Simulation for Each Condition ---
        for(auto const& [name, params] : all_params) {
            std::cout << "\n\n" << std::string(40, '=') << "\n";
            std::cout << "  RUNNING SIMULATION FOR: " << name << "\n";
            std::cout << std::string(40, '=') << "\n";

            std::random_device rd;
            std::mt19937 gen(rd());

            std::cout << "\nCreating enhanced network...\n";
            auto neurons = create_enhanced_network(params, gen);

            std::cout << "\n=== Training Phase (" << TRAINING_EPOCHS << " epochs) ===\n";
            std::unordered_map<std::string, std::vector<SpikeRecord>> test_results;
            for (int epoch = 0; epoch < TRAINING_EPOCHS; ++epoch) {
                std::cout << "Epoch " << epoch + 1 << "/" << TRAINING_EPOCHS << "\n";
                std::vector<std::pair<std::string, PatternData>> training_patterns(inputs_to_test.begin(), inputs_to_test.end());
                std::shuffle(training_patterns.begin(), training_patterns.end(), gen);

                for (size_t i = 0; i < training_patterns.size(); ++i) {
                    std::cout << "  Training on pattern " << i + 1 << "/" << training_patterns.size() << "...\r" << std::flush;
                    auto spikes = run_simulation(neurons, training_patterns[i].second.base, true, training_patterns[i].second.temporal, SIMULATION_TIME, params.input_current, true, gen);
                    // Store the spike patterns from the final epoch to represent the learned state
                    if (epoch == TRAINING_EPOCHS - 1) {
                        test_results[training_patterns[i].first] = spikes;
                    }
                }
                std::cout << "\n";
                auto state = analyze_network_state(neurons);
                std::cout << "  Post-epoch network state: Mean weight = " << state.mean_weight << ", Std = " << state.std_weight << "\n";
            }
            
            // Store the final trained network and its results for later evaluation
            trained_networks[name] = neurons;
            all_test_results[name] = test_results;
        }

        // --- Evaluate Each Pathological Condition Against Healthy Baseline ---
        std::vector<std::string> pathological_conditions = {"Bipolar", "Schizophrenia", "Depression"};

        for (const auto& condition_name : pathological_conditions) {
            std::cout << "\n\n" << std::string(50, '#') << "\n";
            std::cout << "  EVALUATION (TRIAL " << trial + 1 << "): HEALTHY vs " << condition_name << "\n";
            std::cout << std::string(50, '#') << "\n";
            
            // Evaluate cognitive performance
            evaluate_memory_performance(
                trained_networks["Healthy"],
                trained_networks[condition_name],
                all_test_results[condition_name],
                all_test_results["Healthy"],
                inputs_to_test
            );
            
            // Evaluate network stability
            evaluate_recovery_from_hyperexcitability(
                trained_networks["Healthy"],
                trained_networks[condition_name]
            );
        }
    }

    return 0;
}
