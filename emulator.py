# gideon vos, 2025, james cook university
# www.linkedin.com/in/gideonvos
# modified by gemini to include multi-processing for performance enhancement.

import math
import random
import collections
import numpy as np
import pandas as pd
from taipy.gui import Gui
import taipy.gui.builder as tgb
from scipy.spatial.distance import cdist
import plotly.graph_objects as go
import multiprocessing

pd.options.mode.chained_assignment = None

#region network parameters

# an integer specifying the total number of neurons in the network.
# in neuroscience, network size is a critical factor for emergent properties like 
# complex dynamics and information processing capacity.
# larger networks can support more complex representations.
N_NEURONS = 100
# an integer for the number of neurons designated as the input layer.
# these neurons receive external stimuli and are analogous to sensory neurons (e.g., in the retina or thalamus).
N_INPUT_NEURONS = 32
# the number of neurons involved in computation, excluding the input layer.
# these form the cortical column's processing layers.
N_PROCESSING_NEURONS = N_NEURONS - N_INPUT_NEURONS
# the ratio of excitatory neurons to the total number of processing neurons.
# this ratio (typically ~80% excitatory) is a fundamental characteristic of cortical circuits 
# and is crucial for maintaining network stability and function.
EXCITATORY_RATIO = 0.8
# the total number of excitatory neurons in the processing layers.
N_EXCITATORY = int(N_PROCESSING_NEURONS * EXCITATORY_RATIO)
# the total number of inhibitory neurons in the processing layers.
N_INHIBITORY = N_PROCESSING_NEURONS - N_EXCITATORY
# an integer defining how many bits are active ('1') in a sparse input pattern.
# sparse coding is an efficient neural coding strategy where only a small number of neurons are 
# active at any given time, which is energy-efficient and can increase memory capacity.
NUM_ACTIVE_INPUT_BITS = 20
# the number of distinct processing layers in the simulated cortical column.
# the neocortex is organized into distinct layers (typically 6), each with unique cell types and 
# connectivity patterns, supporting hierarchical information processing.
LAYERS = 3
# the number of processing neurons allocated to each layer.
NEURONS_PER_LAYER = N_PROCESSING_NEURONS // LAYERS
# the probability of forming a synaptic connection between neurons that are physically close.
# cortical connectivity is characterized by dense local connections, forming microcircuits that are 
# thought to be the canonical computational units of the cortex.
LOCAL_CONNECTIVITY_PROB = 0.3
# the probability of forming a synaptic connection between neurons that are physically distant.
# long-range connections are crucial for integrating information across different brain regions and layers.
DISTANT_CONNECTIVITY_PROB = 0.05
# the probability of an inhibitory neuron connecting to other nearby neurons.
# lateral inhibition is a key mechanism where an excited neuron inhibits its neighbors, sharpening 
# spatial representations and creating winner-take-all dynamics.
LATERAL_INHIBITION_PROB = 0.4
# the total duration for each simulation run, in milliseconds (ms).
# this determines the time window over which neural dynamics are observed.
SIMULATION_TIME = 100
# the time step for the numerical integration of neuron dynamics, in milliseconds (ms).
# a smaller dt increases the accuracy of the simulation of the continuous hodgkin-huxley equations 
# but requires more computational resources. it's a trade-off between biophysical realism and 
# computational feasibility.
DT = 0.1
# the default synaptic strength for connections originating from excitatory neurons.
# synaptic weight determines the magnitude of influence a presynaptic spike has on the postsynaptic 
# neuron's membrane potential.
SYNAPTIC_WEIGHT_EXCITATORY = 45.0
# the default synaptic strength for connections originating from inhibitory neurons.
SYNAPTIC_WEIGHT_INHIBITORY = 80.0
# the magnitude of the external current injected into active input neurons, in picoamperes (pa).
# this simulates a sensory stimulus driving the network.
INPUT_CURRENT = 400.0
# the duration for which the external input current is applied, in milliseconds (ms).
INPUT_DURATION = 100.0
# the number of times the training patterns are presented to the network.
# repeated exposure to stimuli is necessary for synaptic plasticity mechanisms like stdp to 
# induce stable long-term memories.
TRAINING_EPOCHS = 5
# the time window for spike-timing-dependent plasticity (stdp), in milliseconds (ms).
# if a presynaptic spike occurs within this window before a postsynaptic spike, the synapse 
# strengthens (ltp). if it occurs after, the synapse weakens (ltd). this is a fundamental Hebbian learning rule.
STDP_WINDOW = 50.0
# the threshold of co-activity required to form a new synapse between two neurons.
# synaptogenesis is the formation of new synapses, a form of structural plasticity that allows 
# the network to dynamically rewire itself based on activity, reflecting brain development and learning.
SYNAPTOGENESIS_THRESHOLD = 0.5
# the synaptic weight below which an inactive synapse is removed (pruned).
# synaptic pruning is the process of eliminating weak or unused synapses, which is crucial for 
# refining neural circuits and making them more efficient.
PRUNING_THRESHOLD = 5.0
# the interval, in milliseconds, at which the network checks for synaptogenesis and pruning opportunities.
SYNAPTOGENESIS_INTERVAL = 100.0
# the time window, in milliseconds, over which a neuron's recent spiking activity is averaged.
# this trace of recent activity is used for activity-dependent plasticity rules like synaptogenesis.
ACTIVITY_WINDOW = 50.0
# the number of distinct input patterns to be generated and used for training and testing.
PATTERN_COUNT = 5
# the percentage of available cpu cores to use for parallelized parts of the simulation.
# utilizing multiple cores significantly speeds up computationally intensive tasks like calculating 
# synaptic currents across the network.
CPU_CORE_PERCENTAGE = 75.0
# the number of recent data points to show in the live plots (ion channels, raster).
# focusing on the most recent activity helps in visualizing the immediate response of the network to 
# stimuli without being cluttered by past data.
PLOT_HISTORY = 50
# This parameter represents the concentration of glucose in the bloodstream.
# Glucose is the primary energy substrate for the brain under normal conditions.
# It is transported into the brain across the blood-brain barrier primarily by the
# GLUT1 transporter. Once inside neurons and astrocytes, glucose undergoes glycolysis
# and oxidative phosphorylation to produce ATP. A value of 5.0 mmol/L represents
# typical fasting glucose levels in humans.
BLOOD_GLUCOSE = 5.0
# Represents the concentration of ketone bodies (e.g., β-hydroxybutyrate) in the blood.
# During fasting, prolonged exercise, or ketogenic diets, ketones serve as an alternative
# fuel source for the brain. Ketones are transported via MCT1 and MCT2 (monocarboxylate
# transporters), bypass glycolysis, and enter the TCA cycle to generate ATP.
# Higher ketone levels reduce the brain's reliance on glucose.
BLOOD_KETONES = 0.1
# A scaling factor representing the efficiency or functional capacity of the GLUT1
# transporter. GLUT1 is the primary glucose transporter at the blood-brain barrier.
# An efficiency of 1.0 means 100% normal function. Impaired GLUT1 transport reduces
# glucose uptake into the brain, directly lowering available substrate for ATP
# production via glycolysis and oxidative phosphorylation, and is associated with
# neurological conditions such as GLUT1 deficiency syndrome.
GLUT1_EFFICIENCY = 1.0
# Represents the efficiency of the Pyruvate Dehydrogenase Complex (PDC), which converts
# pyruvate (from glycolysis) into acetyl-CoA, the entry molecule into the TCA cycle.
# Reduced PDC activity limits oxidative phosphorylation and ATP production from glucose,
# and is associated with metabolic disorders, hypoxia, and neurodegenerative disease.
PDC_EFFICIENCY = 1.0
# Efficiency of the MCT1 transporter, which facilitates the uptake of ketone bodies
# and lactate into the brain. MCT1 is particularly important during low-glucose states
# (e.g., fasting) and is upregulated in ketogenic adaptation. Impaired MCT1 function
# reduces access to alternative fuel sources for neurons, decreasing ATP production
# in non-glucose conditions.
MCT1_EFFICIENCY = 1.0
# Represents the efficiency of Complex I (NADH:ubiquinone oxidoreductase) of the
# mitochondrial electron transport chain. Complex I is the first and major entry point
# for electrons from NADH into the respiratory chain, driving proton pumping and
# ATP synthesis via oxidative phosphorylation. Dysfunction in Complex I reduces ATP
# yield and increases reactive oxygen species (ROS), and is linked to neurodegenerative
# diseases like Parkinson's.
COMPLEX_I_EFFICIENCY = 1.0
METABOLIC_SCALING_ALPHA = 0.1

#endregion

#region UI state management

chart_layout = {
    "xaxis": {
        "visible": False,
        "title":None
    },
    "yaxis": {
        "visible": False,
        "title":None
    },
    "title":None
}

intro_visible = True
show_progress = False
simulation_running = False
simulation_progress = 0
simulation_message = ""
visual_visible = False
network_fig = go.Figure(layout=chart_layout)
network_fig.update_layout()
ion_channel_fig = go.Figure(layout=chart_layout)
ion_channel_fig.update_layout()
raster_plot_fig = go.Figure(layout=chart_layout)
raster_plot_fig.update_layout()
atp_plot_fig = go.Figure(layout=chart_layout)
atp_plot_fig.update_layout()
energy_plot_fig = go.Figure(layout=chart_layout)
energy_plot_fig.update_layout()
self_similarity = 0.0
cross_similarity = 0.0
separability_score = 0.0
completion_accuracy = 0.0
show_results = False
help_available = False
help_text = ""


menu = [("reset", "Reset"), ("start", "Start")]

#endregion

#region Neural Classes

class MetabolicComponent:
    """
    Manages the energy metabolism for a single neuron, based on the concepts
    from Joshi et al., 2025, J. Neural Eng.
    """
    def __init__(self, state):
        # --- State Variables (Concentrations in mM) ---
        self.atp = 5.0
        self.adp = 0.5
        self.glucose = 0.0
        self.lactate = 0.0
        self.pyruvate = 0.0
        self.b_hydroxybutyrate = 0.0 # Ketone body
        self.acetyl_coa = 0.0

        # --- Model Parameters (representing enzyme/transporter efficiency) ---
        self.glut1_efficiency = state.GLUT1_EFFICIENCY
        self.pdc_efficiency = state.PDC_EFFICIENCY
        self.mct1_efficiency = state.MCT1_EFFICIENCY
        self.complex_i_efficiency = state.COMPLEX_I_EFFICIENCY

        # --- Reaction Rate Constants (simplified) ---
        self.K_GLYCOLYSIS = 0.1  # Glucose -> Pyruvate
        self.K_KETOLYSIS = 0.15 # Ketones -> Acetyl-CoA
        self.K_PDC = 0.2        # Pyruvate -> Acetyl-CoA
        self.K_TCA_ATP = 0.5    # Acetyl-CoA -> ATP

    def update(self, dt, atp_consumption, global_glucose, global_ketones, global_lactate):
        """
        Update metabolic state for one time step.
        """
        # Substrate Uptake (from extracellular space)
        self.glucose += self.glut1_efficiency * self.K_GLYCOLYSIS * global_glucose * dt
        self.b_hydroxybutyrate += self.mct1_efficiency * self.K_KETOLYSIS * global_ketones * dt
        self.lactate += self.mct1_efficiency * self.K_PDC * global_lactate * dt

        # Glycolysis and Lactate Conversion
        pyruvate_from_glucose = self.glucose * self.K_GLYCOLYSIS * dt
        self.glucose -= pyruvate_from_glucose
        self.pyruvate += pyruvate_from_glucose
        pyruvate_from_lactate = self.lactate * self.K_PDC * dt
        self.lactate -= pyruvate_from_lactate
        self.pyruvate += pyruvate_from_lactate

        # Ketolysis (Ketones -> Acetyl-CoA)
        acetyl_coa_from_ketones = self.b_hydroxybutyrate * self.K_KETOLYSIS * dt
        self.b_hydroxybutyrate -= acetyl_coa_from_ketones
        self.acetyl_coa += acetyl_coa_from_ketones

        # Pyruvate Dehydrogenase (Pyruvate -> Acetyl-CoA)
        acetyl_coa_from_pyruvate = self.pdc_efficiency * self.pyruvate * self.K_PDC * dt
        self.pyruvate -= acetyl_coa_from_pyruvate
        self.acetyl_coa += acetyl_coa_from_pyruvate

        # ATP Generation (TCA Cycle + Oxidative Phosphorylation via Complex I)
        atp_generated = self.complex_i_efficiency * self.acetyl_coa * self.K_TCA_ATP * dt
        self.atp += atp_generated
        self.adp -= atp_generated
        self.acetyl_coa -= atp_generated / 2.0 # simplified stoichiometry

        # ATP Consumption from neural activity
        self.atp -= atp_consumption
        self.adp += atp_consumption

        # Clamp values to be non-negative to prevent model instability
        self.atp = max(0.01, self.atp)
        self.adp = max(0.01, self.adp)
        self.glucose = max(0.0, self.glucose)
        self.lactate = max(0.0, self.lactate)
        self.pyruvate = max(0.0, self.pyruvate)
        self.b_hydroxybutyrate = max(0.0, self.b_hydroxybutyrate)
        self.acetyl_coa = max(0.0, self.acetyl_coa)


class HomeostaticMechanism:
    """
    a class that implements a homeostatic scaling mechanism for synapses.
    """
    def __init__(self, target_rate=2.0, tau_homeostasis=50000.0):
        """
        initializes the homeostatic mechanism.
        
        parameters:
            target_rate (float): the desired average firing rate for the neuron in hz.
            tau_homeostasis (float): the time constant for homeostatic adjustments in ms. a long tau ensures that adjustments are slow 
            and based on long-term activity trends, not short-term fluctuations.
        """
        self.target_rate = target_rate
        self.tau_homeostasis = tau_homeostasis
        self.activity_trace = 0.0
        self.scaling_factor = 1.0
        self.last_update_time = 0.0
    
    def update(self, spike_occurred, current_time, dt):
        """
        updates the activity trace and adjusts the synaptic scaling factor.
        
        parameters:
            spike_occurred (bool): true if the neuron fired in the current time step.
            current_time (float): the current simulation time in ms.
            dt (float): the simulation time step in ms.
        """
        time_diff = current_time - self.last_update_time
        if time_diff > 0:
            decay = math.exp(-time_diff / self.tau_homeostasis)
            self.activity_trace *= decay
            if spike_occurred:
                self.activity_trace += 1.0 / self.tau_homeostasis
            current_rate = self.activity_trace * 1000.0
            rate_error = self.target_rate - current_rate
            self.scaling_factor += rate_error * dt / self.tau_homeostasis
            self.scaling_factor = max(0.1, min(self.scaling_factor, 3.0))
            self.last_update_time = current_time


class Dendrite:
    """
    a class representing a dendrite, the input-receiving structure of a neuron.
    dendrites are complex, branched structures that receive synaptic inputs from other neurons. 
    they are not passive cables; they can have active properties and perform complex computations. 
    this model simplifies this by having two main dendritic compartments ('apical' and 'basal'), 
    which is a common feature of pyramidal neurons. different inputs targeting different compartments 
    is a key feature of cortical circuits.
    """
    def __init__(self, parent_neuron=None, dendrite_type='apical'):
        """
        initializes a dendrite.
        
        parameters:
            parent_neuron (neuron): the neuron to which this dendrite belongs.
            dendrite_type (str): the type of dendrite, e.g., 'apical' or 'basal'.
        """
        self.parent_neuron = parent_neuron
        self.dendrite_type = dendrite_type
        self.synapses = []
        self.synaptic_current = 0.0
        self.position = np.random.uniform(-100, 100, 3)
        
    def add_synapse(self, synapse):
        """adds a synapse to this dendrite."""
        self.synapses.append(synapse)
        
    def accumulate_synaptic_currents(self, simulation_time, dt):
        """
        Sums up the currents from all synapses on this dendrite.
        """
        self.synaptic_current = 0.0
        for synapse in self.synapses:
            # Pass both simulation_time and dt to the synapse
            current = synapse.get_post_synaptic_current(simulation_time, dt)
            current *= synapse.homeostatic_scaling
            self.synaptic_current += current
        return self.synaptic_current
    
    def reset(self):
        """resets the dendrite's state."""
        self.synaptic_current = 0.0
        for synapse in self.synapses:
            synapse.reset_activity()


class Synapse:
    """
    Updated Synapse class with refined metabolic effects.
    """
    def __init__(self, state, weight=50.0, inhibitory=False, delay=1.0, pre_neuron=None, post_neuron=None):
        self.state = state
        self.is_inhibitory = inhibitory
        self.delay = delay
        self.pre_neuron = pre_neuron
        self.post_neuron = post_neuron
        self.weight = weight
        self.initial_weight = weight
        self.max_weight = weight * 3.0
        self.spike_arrival_queue = collections.deque()
        self.current_pulse_duration = 2.0
        self.pulse_end_time = -1
        self.tau_plus = state.STDP_WINDOW
        self.tau_minus = state.STDP_WINDOW
        self.A_plus = 0.08
        self.A_minus = 0.12
        self.last_pre_spike_time = -1
        self.last_post_spike_time = -1
        self.facilitation_factor = 1.0
        self.depression_factor = 1.0
        self.tau_facilitation = 200.0
        self.tau_depression = 500.0
        self.U_facilitation = 0.2
        self.U_depression = 0.5
        self.homeostatic_scaling = 1.0
        self.homeostatic_mechanism = HomeostaticMechanism()
        self.metaplasticity_threshold = 0.1
        self.learning_rate_modifier = 1.0
        self.activity_count = 0
        self.vesicle_pool = 1.0
        self.VESICLE_REPLENISH_RATE = 0.2
        
    def propagate_signal(self, simulation_time):
        self.last_pre_spike_time = simulation_time
        self.vesicle_pool -= 0.1
        self.vesicle_pool = max(0, self.vesicle_pool)
        self.activity_count += 1
        if hasattr(self, 'last_facilitation_time'):
            dt_fac = simulation_time - self.last_facilitation_time
            self.facilitation_factor *= math.exp(-dt_fac / self.tau_facilitation)
            self.depression_factor *= math.exp(-dt_fac / self.tau_depression)
        self.facilitation_factor += self.U_facilitation * (1 - self.facilitation_factor)
        self.depression_factor *= (1 - self.U_depression)
        self.last_facilitation_time = simulation_time
        self.spike_arrival_queue.append(simulation_time + self.delay)
        
    def get_post_synaptic_current(self, simulation_time, dt):
        if self.spike_arrival_queue and simulation_time >= self.spike_arrival_queue[0]:
            self.spike_arrival_queue.popleft()
            self.pulse_end_time = simulation_time + self.current_pulse_duration
        if simulation_time < self.pulse_end_time:
            if self.pre_neuron:
                presynaptic_atp = self.pre_neuron.metabolism.atp
                atp_factor = math.tanh(presynaptic_atp / 2.0)
                activity_fatigue_factor = 1.0 - math.tanh(self.pre_neuron.activity_trace * 1.5)
                self.vesicle_pool += self.VESICLE_REPLENISH_RATE * atp_factor * activity_fatigue_factor * dt
                self.vesicle_pool = min(1.0, self.vesicle_pool)
            effective_weight = self.weight * self.facilitation_factor * self.depression_factor * self.vesicle_pool
            return -effective_weight if self.is_inhibitory else effective_weight
        return 0.0
    
    def apply_stdp(self, post_spike_time):
        if self.is_inhibitory or self.last_pre_spike_time < 0:
            return
        self.last_post_spike_time = post_spike_time
        delta_t = post_spike_time - self.last_pre_spike_time
        delta_w = 0.0
        if 0 < delta_t < self.tau_plus * 3:
            delta_w = self.A_plus * math.exp(-delta_t / self.tau_plus)
        elif 0 > delta_t > -self.tau_minus * 3:
            delta_w = -self.A_minus * math.exp(delta_t / self.tau_minus)
        
        # Metabolic Scaling for Plasticity
        if self.pre_neuron:
            complex_i_eff = self.pre_neuron.metabolism.complex_i_efficiency
            metabolic_learning_modifier = complex_i_eff ** self.state.METABOLIC_SCALING_ALPHA
            delta_w *= metabolic_learning_modifier

        delta_w *= self.learning_rate_modifier
        old_weight = self.weight
        self.weight = max(0.1, min(self.weight + delta_w, self.max_weight))
        if abs(self.weight - old_weight) > self.metaplasticity_threshold:
            self.learning_rate_modifier *= 0.95
        else:
            self.learning_rate_modifier = min(1.0, self.learning_rate_modifier * 1.01)
    
    def apply_homeostatic_scaling(self, simulation_time, dt):
        spike_occurred = (simulation_time < self.pulse_end_time)
        self.homeostatic_mechanism.update(spike_occurred, simulation_time, dt)
        self.homeostatic_scaling = self.homeostatic_mechanism.scaling_factor
        
    def reset_activity(self):
        self.spike_arrival_queue.clear()
        self.pulse_end_time = -1
        self.last_pre_spike_time = -1
        self.last_post_spike_time = -1
        self.facilitation_factor = 1.0
        self.depression_factor = 1.0
        self.activity_count = 0
        self.vesicle_pool = 1.0


class Axon:
    """
    a class representing a neuron's axon, the output structure.
    """
    def __init__(self, length=5000.0, diameter=1.0, myelinated=True, neuron_type='pyramidal'):
        """
        initializes the axon.
        
        parameters:
            length (float): the length of the axon in micrometers.
            diameter (float): the diameter of the axon in micrometers.
            myelinated (bool): true if the axon is myelinated.
            neuron_type (str): the type of neuron this axon belongs to.
        """
        self.length = length
        self.diameter = diameter
        self.is_myelinated = myelinated
        self.neuron_type = neuron_type
        if self.is_myelinated:
            self.conduction_velocity = 6.0 * self.diameter
        else:
            self.conduction_velocity = 0.5 * self.diameter
        self.output_synapses = []
        
    def get_conduction_delay(self):
        """calculates the time it takes for a signal to travel the axon's length."""
        return (self.length / 1000.0) / self.conduction_velocity
        
    def add_output_synapse(self, synapse):
        """adds a synapse to the list of connections this axon makes."""
        self.output_synapses.append(synapse)
        
    def propagate_action_potential(self, simulation_time):
        """initiates signal propagation to all connected synapses."""
        for synapse in self.output_synapses:
            synapse.propagate_signal(simulation_time)


class Neuron:
    def __init__(self, state, neuron_id, excitatory=True, layer=0, position=None):
        self.state = state
        self.id = neuron_id
        self.is_excitatory = excitatory
        self.layer = layer
        self.position = position if position is not None else np.random.uniform(-500, 500, 3)
        self.V_rest = -65.0
        self.C_m = 1.0
        self.g_Na = 120.0
        self.g_K = 36.0
        self.g_L = 0.3
        self.E_Na = 50.0
        self.E_K = -77.0
        self.E_L = -54.387
        self.m = 0.05
        self.h = 0.6
        self.n = 0.32
        self.dendrites = [Dendrite(parent_neuron=self, dendrite_type='apical'), Dendrite(parent_neuron=self, dendrite_type='basal')]
        self.axon = Axon()
        self.spike_times = []
        self.activity_trace = 0.0
        self.tau_activity = state.ACTIVITY_WINDOW
        self.last_activity_update = 0.0
        self.metabolism = MetabolicComponent(state)
        self.ATP_CONSUMPTION_RATE = 2e-5
        self.is_spiking_state = False
        self.reset()

    def reset(self):
        self.membrane_potential = self.V_rest
        self.is_spiking = False
        self.m = 0.05
        self.h = 0.6
        self.n = 0.32
        self.spike_times = []
        self.activity_trace = 0.0
        self.last_activity_update = 0.0
        for dendrite in self.dendrites:
            dendrite.reset()

    def alpha_m(self, V):
        with np.errstate(divide='ignore', invalid='ignore'): val = 0.1 * (V + 40.0) / (1.0 - np.exp(-(V + 40.0) / 10.0)); return val if np.isfinite(val) else 0.1
    def beta_m(self, V): return 4.0 * np.exp(-(V + 65.0) / 18.0)
    def alpha_h(self, V): return 0.07 * np.exp(-(V + 65.0) / 20.0)
    def beta_h(self, V): return 1.0 / (1.0 + np.exp(-(V + 35.0) / 10.0))
    def alpha_n(self, V):
        with np.errstate(divide='ignore', invalid='ignore'): val = 0.01 * (V + 55.0) / (1.0 - np.exp(-(V + 55.0) / 10.0)); return val if np.isfinite(val) else 0.1
    def beta_n(self, V): return 0.125 * np.exp(-(V + 65) / 80.0)

    def get_total_synaptic_current(self, simulation_time, dt):
        total_current = 0.0
        for dendrite in self.dendrites:
            dendrite_current = dendrite.accumulate_synaptic_currents(simulation_time, dt)
            total_current += dendrite_current * (0.7 if dendrite.dendrite_type == 'apical' else 1.0)
        return total_current
    
    def update_activity_trace(self, simulation_time, spike_occurred):
        time_diff = simulation_time - self.last_activity_update
        if time_diff > 0:
            decay = math.exp(-time_diff / self.tau_activity)
            self.activity_trace *= decay
            if spike_occurred:
                self.activity_trace += 1.0 / self.tau_activity
            self.last_activity_update = simulation_time

    def update(self, dt, t, training_mode, external_current):
        self.is_spiking = False
        I_syn = self.get_total_synaptic_current(t, dt)
        I_total = I_syn + external_current
        I_Na = self.g_Na * (self.m**3) * self.h * (self.membrane_potential - self.E_Na)
        I_K_orig = self.g_K * (self.n**4) * (self.membrane_potential - self.E_K)
        I_L = self.g_L * (self.membrane_potential - self.E_L)

        atp_consumed = (abs(I_Na) + abs(I_K_orig)) * self.ATP_CONSUMPTION_RATE * dt
        self.metabolism.update(dt, atp_consumed, self.state.BLOOD_GLUCOSE, self.state.BLOOD_KETONES, 1.0)

        atp_factor = math.tanh(self.metabolism.atp / 2.0)
        effective_E_K = self.E_K * atp_factor + self.V_rest * (1 - atp_factor)
        I_K_eff = self.g_K * (self.n**4) * (self.membrane_potential - effective_E_K)

        dV_dt = (I_total - (I_Na + I_K_eff + I_L)) / self.C_m
        if not np.isfinite(dV_dt): dV_dt = 0.0

        self.m += dt * (self.alpha_m(self.membrane_potential) * (1 - self.m) - self.beta_m(self.membrane_potential) * self.m)
        self.h += dt * (self.alpha_h(self.membrane_potential) * (1 - self.h) - self.beta_h(self.membrane_potential) * self.h)
        self.n += dt * (self.alpha_n(self.membrane_potential) * (1 - self.n) - self.beta_n(self.membrane_potential) * self.n)
        self.membrane_potential += dV_dt * dt
        self.m = np.clip(self.m, 0, 1); self.h = np.clip(self.h, 0, 1); self.n = np.clip(self.n, 0, 1)
        self.membrane_potential = np.clip(self.membrane_potential, -100.0, 50.0)

        spike_occurred = False
        if self.membrane_potential > 0 and not self.is_spiking_state:
            firing_success_prob = math.tanh(self.metabolism.atp)
            if random.random() < firing_success_prob:
                self.is_spiking_state = True
                self.is_spiking = True
                spike_occurred = True
                self.spike(t, training_mode)
            else:
                self.membrane_potential = self.V_rest
                self.is_spiking_state = False
        elif self.membrane_potential < 0:
            self.is_spiking_state = False
        
        self.update_activity_trace(t, spike_occurred)
        return atp_consumed

    def spike(self, t, training_mode):
        self.spike_times.append(t)
        self.axon.propagate_action_potential(t)
        if training_mode:
            for dendrite in self.dendrites:
                for synapse in dendrite.synapses:
                    synapse.apply_stdp(t)
                    
    def connect_to(self, target_neuron, weight, inhibitory):
        if not target_neuron or target_neuron.id == self.id:
            return
        distance = np.linalg.norm(self.position - target_neuron.position)
        base_delay = self.axon.get_conduction_delay()
        distance_delay = distance / 100.0
        total_delay = base_delay + distance_delay
        new_synapse = Synapse(self.state, weight=weight, inhibitory=inhibitory, delay=total_delay, pre_neuron=self, post_neuron=target_neuron)
        self.axon.add_output_synapse(new_synapse)
        target_neuron.dendrites[1 if inhibitory else 0].add_synapse(new_synapse)
    
    def add_activity_dependent_synapse(self, target_neuron, simulation_time):
        if not target_neuron or target_neuron.id == self.id: return False
        if self.layer == 0 and target_neuron.layer != 1: return False
        if self.layer >= 1 and abs(self.layer - target_neuron.layer) > 1: return False
        if self.activity_trace * target_neuron.activity_trace < self.state.SYNAPTOGENESIS_THRESHOLD: return False
        for dendrite in target_neuron.dendrites:
            if any(synapse.pre_neuron == self for synapse in dendrite.synapses): return False
        distance = np.linalg.norm(self.position - target_neuron.position)
        prob = self.state.LOCAL_CONNECTIVITY_PROB if distance < 100 else self.state.DISTANT_CONNECTIVITY_PROB * math.exp(-distance / 300.0)
        if random.random() >= prob: return False
        weight = self.state.SYNAPTIC_WEIGHT_EXCITATORY if self.is_excitatory else self.state.SYNAPTIC_WEIGHT_INHIBITORY
        self.connect_to(target_neuron, weight * (0.7 + random.random() * 0.6), not self.is_excitatory)
        return True
    
    def prune_inactive_synapses(self):
        pruned_count = 0
        atp_factor = math.tanh(self.metabolism.atp / 2.0)
        effective_pruning_threshold = self.state.PRUNING_THRESHOLD / max(0.1, atp_factor)
        for dendrite in self.dendrites:
            original_count = len(dendrite.synapses)
            synapses_to_keep = [s for s in dendrite.synapses if s.weight >= effective_pruning_threshold or s.activity_count > 0]
            pruned_synapses = [s for s in dendrite.synapses if s not in synapses_to_keep]
            for synapse in pruned_synapses:
                if synapse.pre_neuron and synapse in synapse.pre_neuron.axon.output_synapses:
                    synapse.pre_neuron.axon.output_synapses.remove(synapse)
            dendrite.synapses = synapses_to_keep
            pruned_count += original_count - len(synapses_to_keep)
        return pruned_count


class PyramidalNeuron(Neuron):
    def __init__(self, state, neuron_id, layer=0, position=None):
        super().__init__(state, neuron_id, excitatory=True, layer=layer, position=position)
        self.axon = Axon(length=8000.0 + np.random.normal(0, 1000.0), myelinated=True, neuron_type='pyramidal')


class BasketCell(Neuron):
    def __init__(self, state, neuron_id, layer=0, position=None):
        super().__init__(state, neuron_id, excitatory=False, layer=layer, position=position)
        self.axon = Axon(length=2000.0 + np.random.normal(0, 500.0), myelinated=False, neuron_type='basket')

#endregion

#region Vectorized Functions

def vectorized_alpha_m(V):
    with np.errstate(divide='ignore', invalid='ignore'):
        vals = 0.1 * (V + 40.0) / (1.0 - np.exp(-(V + 40.0) / 10.0))
        vals[~np.isfinite(vals)] = 0.1
    return vals


def vectorized_beta_m(V):
    return 4.0 * np.exp(-(V + 65.0) / 18.0)


def vectorized_alpha_h(V):
    return 0.07 * np.exp(-(V + 65.0) / 20.0)


def vectorized_beta_h(V):
    return 1.0 / (1.0 + np.exp(-(V + 35.0) / 10.0))


def vectorized_alpha_n(V):
    with np.errstate(divide='ignore', invalid='ignore'):
        vals = 0.01 * (V + 55.0) / (1.0 - np.exp(-(V + 55.0) / 10.0))
        vals[~np.isfinite(vals)] = 0.1
    return vals


def vectorized_beta_n(V):
    return 0.125 * np.exp(-(V + 65.0) / 80.0)


def vectorized_neuron_update(potentials, m, h, n, I_total, dt, g_Na, g_K, g_L, E_Na, E_K, E_L, C_m):
    I_Na = g_Na * (m**3) * h * (potentials - E_Na)
    I_K = g_K * (n**4) * (potentials - E_K)
    I_L = g_L * (potentials - E_L)
    dV_dt = (I_total - (I_Na + I_K + I_L)) / C_m
    m_new = m + dt * (vectorized_alpha_m(potentials) * (1.0 - m) - vectorized_beta_m(potentials) * m)
    h_new = h + dt * (vectorized_alpha_h(potentials) * (1.0 - h) - vectorized_beta_h(potentials) * h)
    n_new = n + dt * (vectorized_alpha_n(potentials) * (1.0 - n) - vectorized_beta_n(potentials) * n)
    potentials_new = potentials + dV_dt * dt
    return (
        np.clip(potentials_new, -100.0, 50.0),
        np.clip(m_new, 0.0, 1.0),
        np.clip(h_new, 0.0, 1.0),
        np.clip(n_new, 0.0, 1.0)
    )


def vectorized_metabolism_update(dt, atp, adp, glucose, lactate, pyruvate, b_hydroxybutyrate, acetyl_coa,
                                atp_consumption, global_glucose, global_ketones, global_lactate,
                                glut1_eff, pdc_eff, mct1_eff, complex_i_eff):
    # Reaction Rate Constants
    K_GLYCOLYSIS = 0.1
    K_KETOLYSIS = 0.15
    K_PDC = 0.2
    K_TCA_ATP = 0.5
    
    # Substrate Uptake from global environment
    glucose += glut1_eff * K_GLYCOLYSIS * global_glucose * dt
    b_hydroxybutyrate += mct1_eff * K_KETOLYSIS * global_ketones * dt
    lactate += mct1_eff * K_PDC * global_lactate * dt

    # Glycolysis and Lactate Conversion
    pyruvate_from_glucose = glucose * K_GLYCOLYSIS * dt
    glucose -= pyruvate_from_glucose
    pyruvate += pyruvate_from_glucose
    pyruvate_from_lactate = lactate * K_PDC * dt
    lactate -= pyruvate_from_lactate
    pyruvate += pyruvate_from_lactate

    # Ketolysis (Ketones -> Acetyl-CoA)
    acetyl_coa_from_ketones = b_hydroxybutyrate * K_KETOLYSIS * dt
    b_hydroxybutyrate -= acetyl_coa_from_ketones
    acetyl_coa += acetyl_coa_from_ketones

    # Pyruvate Dehydrogenase (Pyruvate -> Acetyl-CoA)
    acetyl_coa_from_pyruvate = pdc_eff * pyruvate * K_PDC * dt
    pyruvate -= acetyl_coa_from_pyruvate
    acetyl_coa += acetyl_coa_from_pyruvate

    # ATP Generation (TCA Cycle + Oxidative Phosphorylation via Complex I)
    atp_generated = complex_i_eff * acetyl_coa * K_TCA_ATP * dt
    atp += atp_generated
    adp -= atp_generated
    acetyl_coa -= atp_generated / 2.0

    # ATP Consumption from neural activity
    atp -= atp_consumption
    adp += atp_consumption

    # Clamp values to be non-negative to prevent model instability
    np.clip(atp, 0.01, None, out=atp)
    np.clip(adp, 0.01, None, out=adp)
    np.clip(glucose, 0.0, None, out=glucose)
    np.clip(lactate, 0.0, None, out=lactate)
    np.clip(pyruvate, 0.0, None, out=pyruvate)
    np.clip(b_hydroxybutyrate, 0.0, None, out=b_hydroxybutyrate)
    np.clip(acetyl_coa, 0.0, None, out=acetyl_coa)
    return atp, adp, glucose, lactate, pyruvate, b_hydroxybutyrate, acetyl_coa

#endregion

#region Network Management

def create_network(state):
    """
    builds the entire neural network structure.

    parameters:
        state: the application state object containing all simulation parameters.
        
    returns:
        list: a list of all neuron objects in the network.
    """
    neurons = []
    state.simulation_progress = 0
    state.refresh("simulation_progress")
    state.simulation_message = "Creating input neurons..."
    state.refresh("simulation_message")
    input_grid_size = int(np.sqrt(state.N_INPUT_NEURONS))
    for i in range(state.N_INPUT_NEURONS):
        x = (i % input_grid_size) * 50 - input_grid_size * 25
        y = (i // input_grid_size) * 50 - input_grid_size * 25
        z = 0
        position = np.array([x, y, z])
        neurons.append(PyramidalNeuron(state=state, neuron_id=i, layer=0, position=position))
        state.simulation_progress = int((i/(state.N_INPUT_NEURONS-1))*100)
        state.refresh("simulation_progress")
    
    state.simulation_progress = 0
    state.refresh("simulation_progress")
    state.simulation_message = "Creating excitatory and inhibitory neurons..."
    state.refresh("simulation_message")
    for layer in range(1, state.LAYERS + 1):
        layer_neurons = []
        
        for i in range(int(state.NEURONS_PER_LAYER * state.EXCITATORY_RATIO)):
            x = np.random.uniform(-400, 400)
            y = np.random.uniform(-400, 400)
            z = layer * 200
            position = np.array([x, y, z])
            neuron_id = state.N_INPUT_NEURONS + (layer - 1) * state.NEURONS_PER_LAYER + i
            layer_neurons.append(PyramidalNeuron(state=state, neuron_id=neuron_id, layer=layer, position=position))
            
        for i in range(int(state.NEURONS_PER_LAYER * (1 - state.EXCITATORY_RATIO))):
            x = np.random.uniform(-400, 400)
            y = np.random.uniform(-400, 400)
            z = layer * 200
            position = np.array([x, y, z])
            neuron_id = state.N_INPUT_NEURONS + (layer - 1) * state.NEURONS_PER_LAYER + int(state.NEURONS_PER_LAYER * state.EXCITATORY_RATIO) + i
            layer_neurons.append(BasketCell(state=state, neuron_id=neuron_id, layer=layer, position=position))
        state.simulation_progress = int((layer/(state.LAYERS))*100)
        state.refresh("simulation_progress")
        random.shuffle(layer_neurons)
        neurons.extend(layer_neurons)
    
    input_neurons = neurons[:state.N_INPUT_NEURONS]
    processing_neurons = neurons[state.N_INPUT_NEURONS:]
    state.simulation_progress = 0
    state.refresh("simulation_progress")
    state.simulation_message = "Connecting first processing layer..."
    state.refresh("simulation_message")
    i = 0
    for pre_neuron in input_neurons:
        for post_neuron in processing_neurons:
            if post_neuron.layer == 1:
                distance = np.linalg.norm(pre_neuron.position - post_neuron.position)
                connection_prob = state.LOCAL_CONNECTIVITY_PROB * math.exp(-distance / 200.0)
                if random.random() < connection_prob:
                    pre_neuron.connect_to(post_neuron, state.SYNAPTIC_WEIGHT_EXCITATORY * (0.8 + random.random() * 0.4), False)
        i = i + 1
        state.simulation_progress = int((i/(len(input_neurons) - 1))*100)
        state.refresh("simulation_progress")
    
    state.simulation_progress = 0
    state.refresh("simulation_progress")
    state.simulation_message = "Connecting processing neurons with distance-dependent probabilities..."
    state.refresh("simulation_message")
    positions = np.array([neuron.position for neuron in processing_neurons])
    layers = np.array([neuron.layer for neuron in processing_neurons])
    is_excitatory = np.array([neuron.is_excitatory for neuron in processing_neurons])
    distances = cdist(positions, positions)
    max_distance = 500 * 5
    for i, pre_neuron in enumerate(processing_neurons):
        close_indices = np.where(distances[i] < max_distance)[0]
        for j in close_indices:
            if i == j:
                continue
            post_neuron = processing_neurons[j]
            distance = distances[i, j]
            if abs(layers[i] - layers[j]) <= 1:
                if distance < 100:
                    connection_prob = state.LOCAL_CONNECTIVITY_PROB
                else:
                    connection_prob = state.DISTANT_CONNECTIVITY_PROB * math.exp(-distance / 300.0)
            else:
                connection_prob = state.DISTANT_CONNECTIVITY_PROB * math.exp(-distance / 500.0)
            if not is_excitatory[i]:
                connection_prob *= 2.0
            if random.random() < connection_prob:
                weight = state.SYNAPTIC_WEIGHT_EXCITATORY if is_excitatory[i] else state.SYNAPTIC_WEIGHT_INHIBITORY
                weight *= (0.7 + random.random() * 0.6)
                pre_neuron.connect_to(post_neuron, weight, not is_excitatory[i])
        i = i + 1
        state.simulation_progress = int((i/(len(processing_neurons)-1))*100)
        state.refresh("simulation_progress")
    return neurons


def update_network_connectivity(neurons, simulation_time):
    """
    performs structural plasticity: activity-dependent synaptogenesis and pruning.
    """
    new_synapses = 0
    pruned_synapses = 0
    for pre_neuron in neurons:
        potential_targets = [
            n for n in neurons
            if n.id != pre_neuron.id and
            ((pre_neuron.layer == 0 and n.layer == 1) or
             (pre_neuron.layer >= 1 and abs(pre_neuron.layer - n.layer) <= 1))
        ]
        sample_size = min(50, len(potential_targets))
        if sample_size > 0:
            targets = random.sample(potential_targets, sample_size)
            for target in targets:
                if pre_neuron.add_activity_dependent_synapse(target, simulation_time):
                    new_synapses += 1
    for neuron in neurons:
        pruned_count = neuron.prune_inactive_synapses()
        pruned_synapses += pruned_count
    return new_synapses, pruned_synapses


def create_sparse_representation(input_char, vector_size, num_active_bits):
    """
    creates a sparse binary vector representation for a given input character.
    """
    random.seed(ord(input_char))
    representation = ['0'] * vector_size
    cluster_size = 8
    num_clusters = num_active_bits // cluster_size
    
    for cluster in range(num_clusters):
        center = random.randint(cluster_size, vector_size - cluster_size)
        for _ in range(cluster_size):
            offset = random.randint(-cluster_size//2, cluster_size//2)
            idx = max(0, min(vector_size - 1, center + offset))
            representation[idx] = '1'
    
    active_count = sum(1 for bit in representation if bit == '1')
    if active_count < num_active_bits:
        inactive_indices = [i for i, bit in enumerate(representation) if bit == '0']
        additional_bits = random.sample(inactive_indices, min(num_active_bits - active_count, len(inactive_indices)))
        for idx in additional_bits:
            representation[idx] = '1'
    random.seed()
    return ''.join(representation)


def create_spatiotemporal_patterns(num_patterns, vector_size, num_active_bits):
    """
    generates complex spatiotemporal patterns for training and testing.
    """
    base_features = [create_sparse_representation(str(i), vector_size, num_active_bits // 2) for i in range(num_patterns * 2)]
    patterns = {}
    for i in range(num_patterns):
        pattern1 = list(base_features[i])
        pattern2 = list(base_features[i + num_patterns])
        combined_pattern = ['1' if b1 == '1' or b2 == '1' else '0' for b1, b2 in zip(pattern1, pattern2)]
        temporal_sequence = []
        for t in range(4):
            sequence_item = list(combined_pattern)
            for j in range(t * 5, (t + 1) * 5):
                if j < len(sequence_item):
                    sequence_item[j] = '1'
            temporal_sequence.append("".join(sequence_item))
        patterns[f'complex_{i}'] = {
            'base': "".join(combined_pattern),
            'temporal': temporal_sequence
        }
    return patterns


def analyze_network_state(neurons):
    """calculates statistics about the network's synaptic weights."""
    weights = []
    for neuron in neurons:
        for dendrite in neuron.dendrites:
            for synapse in dendrite.synapses:
                weights.append(synapse.weight)
    if not weights: return {'mean_weight': 0, 'std_weight': 0}
    return {
        'mean_weight': np.mean(weights),
        'std_weight': np.std(weights),
    }


def run_simulation(state, neurons, input_pattern, training_mode, temporal_patterns=None):
    for neuron in neurons:
        neuron.reset()
    recorded_spikes, time_steps = [], np.arange(0, state.SIMULATION_TIME, state.DT)
    last_connectivity_update, n_count = 0.0, len(neurons)
    
    time_points, avg_m, avg_h, avg_n, avg_atp = [], [], [], [], []
    raster_exc_t, raster_exc_id, raster_inh_t, raster_inh_id = [], [], [], []
    sim_energy, scaled_energy, energy_t = [], [], []
    energy_scaling_factor = 86e9 / n_count

    for i, t in enumerate(time_steps):
        state.simulation_progress = int(100 * (i + 1) / len(time_steps))
        current_pattern = input_pattern
        if temporal_patterns and t < state.INPUT_DURATION * len(temporal_patterns):
            pattern_index = int(t / state.INPUT_DURATION)
            current_pattern = temporal_patterns[pattern_index]
        
        external_currents = np.zeros(n_count)
        if t < state.INPUT_DURATION * (len(temporal_patterns) if temporal_patterns else 1):
            active_indices = [idx for idx, bit in enumerate(current_pattern) if bit == '1']
            external_currents[active_indices] = state.INPUT_CURRENT

        total_atp_consumed_this_step = 0
        for j, neuron in enumerate(neurons):
            atp_consumed = neuron.update(state.DT, t, training_mode, external_currents[j])
            total_atp_consumed_this_step += atp_consumed
            if neuron.is_spiking:
                recorded_spikes.append({'time': t, 'neuron_id': neuron.id, 'layer': neuron.layer})
                if neuron.is_excitatory:
                    raster_exc_t.append(t); raster_exc_id.append(neuron.id)
                else:
                    raster_inh_t.append(t); raster_inh_id.append(neuron.id)
        
        #if training_mode and t - last_connectivity_update >= state.SYNAPTOGENESIS_INTERVAL:
        #    _, _ = update_network_connectivity(state, neurons, t)
        #    last_connectivity_update = t
        
        # pdate plot data
        history_slice = slice(-state.PLOT_HISTORY, None)
        time_points.append(t)
        avg_m.append(np.mean([n.m for n in neurons])); 
        avg_h.append(np.mean([n.h for n in neurons])); 
        avg_n.append(np.mean([n.n for n in neurons])); 
        avg_atp.append(np.mean([n.metabolism.atp for n in neurons]))
        sim_energy.append(total_atp_consumed_this_step)
        scaled_energy.append(total_atp_consumed_this_step * energy_scaling_factor)
        energy_t.append(t)

        state.ion_channel_fig.data[0].x = time_points[history_slice]; 
        state.ion_channel_fig.data[0].y = avg_m[history_slice]
        state.ion_channel_fig.data[1].x = time_points[history_slice]; 
        state.ion_channel_fig.data[1].y = avg_h[history_slice]
        state.ion_channel_fig.data[2].x = time_points[history_slice]; 
        state.ion_channel_fig.data[2].y = avg_n[history_slice]
        state.raster_plot_fig.data[0].x = np.array(raster_exc_t)[-state.PLOT_HISTORY*2:]; 
        state.raster_plot_fig.data[0].y = np.array(raster_exc_id)[-state.PLOT_HISTORY*2:]
        state.raster_plot_fig.data[1].x = np.array(raster_inh_t)[-state.PLOT_HISTORY*2:]; 
        state.raster_plot_fig.data[1].y = np.array(raster_inh_id)[-state.PLOT_HISTORY*2:]
        state.atp_plot_fig.data[0].x = time_points[history_slice]; 
        state.atp_plot_fig.data[0].y = avg_atp[history_slice]
        state.energy_plot_fig.data[0].x = energy_t[history_slice]; 
        state.energy_plot_fig.data[0].y = scaled_energy[history_slice]
        state.refresh("ion_channel_fig"); 
        state.refresh("raster_plot_fig"); 
        state.refresh("atp_plot_fig"); 
        state.refresh("energy_plot_fig")
        state.network_fig = create_network_visualization(state, neurons)
        state.refresh("network_fig")
        state.refresh("simulation_progress")

    return recorded_spikes


def extract_neural_features(state, spikes, time_window=100):
    """
    extracts key features from the spike data of a simulation run.
    """
    features = {}
    layer_spikes = {}
    for spike in spikes:
        layer = spike['layer']
        if layer not in layer_spikes:
            layer_spikes[layer] = []
        layer_spikes[layer].append(spike)
    for layer, layer_spike_list in layer_spikes.items():
        layer_features = {}
        layer_features['spike_count'] = len(layer_spike_list)
        if layer_spike_list:
            times = [s['time'] for s in layer_spike_list]
            layer_features['spike_duration'] = max(times) - min(times) if times else 0
            time_bins = np.arange(0, state.SIMULATION_TIME, time_window)
            spike_counts, _ = np.histogram(times, bins=time_bins)
            layer_features['firing_rate_profile'] = spike_counts
        else:
            layer_features.update({
                'spike_duration': 0,
                'firing_rate_profile': np.array([]),
            })
        features[f'layer_{layer}'] = layer_features
    return features


def calculate_pattern_similarity(features1, features2):
    """calculates the similarity between the neural responses to two different patterns."""
    similarities = {}
    all_layers = set(features1.keys()) | set(features2.keys())
    for layer in all_layers:
        layer_sim = {}
        f1 = features1.get(layer, {})
        f2 = features2.get(layer, {})
        s1_count = f1.get('spike_count', 0)
        s2_count = f2.get('spike_count', 0)
        max_spikes = max(s1_count, s2_count)
        if max_spikes > 0:
            layer_sim['spike_count'] = 1 - abs(s1_count - s2_count) / max_spikes
        else:
            layer_sim['spike_count'] = 1.0
        profile1 = f1.get('firing_rate_profile', np.array([]))
        profile2 = f2.get('firing_rate_profile', np.array([]))
        if profile1.size > 0 and profile2.size > 0:
            min_len = min(len(profile1), len(profile2))
            p1_norm = profile1[:min_len]
            p2_norm = profile2[:min_len]
            if np.sum(p1_norm) > 0 and np.sum(p2_norm) > 0:
                p1_norm = p1_norm / np.sum(p1_norm)
                p2_norm = p2_norm / np.sum(p2_norm)
                layer_sim['firing_profile'] = 1 - np.sum(np.abs(p1_norm - p2_norm)) / 2
            else:
                layer_sim['firing_profile'] = 1.0 if np.sum(p1_norm) == np.sum(p2_norm) else 0.0
        else:
            layer_sim['firing_profile'] = 1.0 if profile1.size == profile2.size else 0.0
        similarities[layer] = layer_sim
    return similarities


def get_average_similarity(sim_dict):
    """calculates the average similarity score from a similarity dictionary."""
    all_scores = []
    for layer_sim in sim_dict.values():
        all_scores.extend(layer_sim.values())
    return np.mean(all_scores) if all_scores else 0.0


def evaluate_memory_performance(state, neurons, test_results, original_patterns):
    """
    evaluates the network's memory performance based on pattern separation and completion.
    """
    pattern_features = {name: extract_neural_features(state, spikes) for name, spikes in test_results.items()}
    pattern_names = [name for name, _ in original_patterns]
    self_similarities = []
    cross_similarities = []

    # calculate pattern similarities
    for i in range(len(pattern_names)):
        name1 = pattern_names[i]
        features1 = pattern_features[name1]
        self_similarities.append(1.0)
        
        for j in range(i + 1, len(pattern_names)):
            name2 = pattern_names[j]
            features2 = pattern_features[name2]
            similarity = calculate_pattern_similarity(features1, features2)
            avg_sim = get_average_similarity(similarity)
            cross_similarities.append(avg_sim)

    state.self_similarity =avg_self_sim = np.mean(self_similarities) if self_similarities else 0.0
    avg_cross_sim = np.mean(cross_similarities) if cross_similarities else 0.0
    separability_score = avg_self_sim - avg_cross_sim
    state.self_similarity = avg_self_sim
    state.cross_similarity = avg_cross_sim
    state.separability_score = separability_score
    
    base_patterns = {}
    for name, pattern_data in original_patterns:
        if isinstance(pattern_data, dict) and 'base' in pattern_data:
            base_patterns[name] = pattern_data['base']
        else:
            base_patterns[name] = pattern_data
    completion_accuracies = []
    
    # test pattern completion
    for name in pattern_names[:3]:
        if name not in base_patterns:
            continue
        original_pattern = base_patterns[name]
        partial_pattern_list = list(original_pattern)
        active_indices = [i for i, bit in enumerate(partial_pattern_list) if bit == '1']
        if len(active_indices) > 1:
            to_remove = random.sample(active_indices, len(active_indices) // 2)
            for idx in to_remove:
                partial_pattern_list[idx] = '0'
        partial_pattern = "".join(partial_pattern_list)
        completed_spikes = run_simulation(state, neurons, partial_pattern, training_mode=False)
        completed_features = extract_neural_features(state, completed_spikes)
        original_features = pattern_features[name]
        similarity = calculate_pattern_similarity(completed_features, original_features)
        avg_sim = get_average_similarity(similarity)
        completion_accuracies.append(avg_sim)
    state.completion_accuracy = np.mean(completion_accuracies) if completion_accuracies else 0.0


def create_network_visualization(state, neurons) -> go.Figure:
    """
    creates a 2d visualization of the neural network's spatial layout and activity.
    """
    fig = go.Figure()
    layers = {}
    for neuron in neurons:
        layer = neuron.layer
        if layer not in layers:
            layers[layer] = {'excitatory': [], 'inhibitory': []}
        
        if neuron.is_excitatory:
            layers[layer]['excitatory'].append(neuron)
        else:
            layers[layer]['inhibitory'].append(neuron)

    layer_colors = {
        0: '#00ff88',
        1: '#00ccff',
        2: '#ffaa00',
        3: '#ff66ff',
        4: '#66ff66',
        5: '#ffff66',
        6: '#ff6666'
    }

    for layer_num in sorted(layers.keys()):
        layer_data = layers[layer_num]
        base_color = layer_colors.get(layer_num, '#ffffff')
        if layer_data['excitatory']:
            exc_neurons = layer_data['excitatory']
            layer_name = 'input' if layer_num == 0 else 'excitatory'
            fig.add_trace(go.Scattergl(
                x=[n.position[0] for n in exc_neurons],
                y=[n.position[1] for n in exc_neurons],
                mode='markers',
                name=layer_name,
                text=['Excitatory'],
                hovertemplate='Excitatory<extra></extra>',
                marker=dict(
                    color=base_color, 
                    size=8 if layer_num == 0 else 6,
                    symbol='circle',
                    line=dict(width=1, color='white') if layer_num == 0 else dict(width=0)
                )
            ))
        if layer_data['inhibitory']:
            inh_neurons = layer_data['inhibitory']
            fig.add_trace(go.Scattergl(
                x=[n.position[0] for n in inh_neurons],
                y=[n.position[1] for n in inh_neurons],
                mode='markers',
                name='inhibitory',
                text=['Inhibitory'],
                hovertemplate='Inhibitory<extra></extra>',
                marker=dict(
                    color='#ff4444', 
                    size=7, 
                    symbol='diamond',
                    line=dict(width=1, color='white'),
                )
            ))

    all_synapses = []
    active_synapses = []
    spiking_neurons = set(n.id for n in neurons if n.is_spiking)
    for neuron in neurons:
        for dendrite in neuron.dendrites:
            for synapse in dendrite.synapses:
                try:
                    pre_neuron = synapse.pre_neuron
                    post_neuron = synapse.post_neuron
                    if pre_neuron and post_neuron:
                        synapse_data = {
                            'x': [pre_neuron.position[0], post_neuron.position[0]],
                            'y': [pre_neuron.position[1], post_neuron.position[1]],
                            'pre_id': pre_neuron.id,
                            'post_id': post_neuron.id,
                            'weight': synapse.weight,
                            'is_inhibitory': synapse.is_inhibitory
                        }
                        all_synapses.append(synapse_data)
                        if (pre_neuron.id in spiking_neurons or 
                            post_neuron.id in spiking_neurons):
                            active_synapses.append(synapse_data)
                except (AttributeError, TypeError):
                    continue

    for synapse in all_synapses:
        if synapse in active_synapses:
            continue
            
        line_width = 0.3
        line_color = '#444444'
        if synapse['is_inhibitory']:
            line_width = 0.5
            line_color = '#666666'
        fig.add_trace(go.Scattergl(
            x=synapse['x'],
            y=synapse['y'],
            mode='lines',
            line=dict(color=line_color, width=line_width),
            showlegend=False,
            hoverinfo='skip'
        ))
    for synapse in active_synapses:
        line_width = 0.5
        line_color = '#ffffff'
        fig.add_trace(go.Scattergl(
            x=synapse['x'],
            y=synapse['y'],
            mode='lines',
            line=dict(color=line_color, width=line_width),
            showlegend=False,
            hoverinfo='skip'
        ))
    active_exc_neurons = [n for n in neurons if n.is_spiking and n.is_excitatory]
    active_inh_neurons = [n for n in neurons if n.is_spiking and not n.is_excitatory]
    if active_exc_neurons:
        fig.add_trace(go.Scattergl(
            x=[n.position[0] for n in active_exc_neurons],
            y=[n.position[1] for n in active_exc_neurons],
            mode='markers',
            name='spiking',
            text=['Spiking'],
            hovertemplate='%{text}<extra></extra>',
            marker=dict(
                color='white', 
                size=12, 
                symbol='circle-open', 
                line=dict(width=2, color='white')
            ),
            showlegend=False
        ))
    if active_inh_neurons:
        fig.add_trace(go.Scattergl(
            x=[n.position[0] for n in active_inh_neurons],
            y=[n.position[1] for n in active_inh_neurons],
            mode='markers',
            name='spiking inhibitory',
            text=['Spiking Inhibitory'],
            hovertemplate='Spiking Inhibitory<extra></extra>',
            marker=dict(
                color='white', 
                size=14, 
                symbol='diamond-open', 
                line=dict(width=2, color='white')
            ),
            showlegend=False
        ))
    fig.update_layout(
        showlegend=False,
        plot_bgcolor='#0d1421',
        paper_bgcolor='#1a1a2e',
        font_color='white',
        xaxis=dict(
            showgrid=False, 
            zeroline=False, 
            visible=False,
            scaleanchor="y",
            scaleratio=1
        ),
        yaxis=dict(
            showgrid=False, 
            zeroline=False, 
            visible=False
        ),
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor='rgba(26, 26, 46, 0.8)',
            bordercolor='white',
            borderwidth=1
        ),
        margin=dict(l=10, r=10, t=10, b=10),
        modebar=dict(remove=['zoom', 'pan', 'select', 'lasso2d', 'zoomIn2d', 'zoomOut2d', 'autoScale2d', 'resetScale2d'])
    )
    return fig


def create_ion_channel_plot(last_n=50):
    """
    creates an empty plot to visualize the average state of ion channel gating variables.
    
    parameters:
        last_n (int): the number of recent time steps to display. this parameter is conceptually set here but implemented in the `run_simulation` loop.
        
    returns:
        go.figure: an empty plotly figure object configured for the ion channel data.
    """
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=[], y=[], mode='lines', name='Na+ Activation (m)', line=dict(color='yellow')))
    fig.add_trace(go.Scattergl(x=[], y=[], mode='lines', name='Na+ Inactivation (h)', line=dict(color='red')))
    fig.add_trace(go.Scattergl(x=[], y=[], mode='lines', name='K+ Activation (n)', line=dict(color='blue')))
    fig.update_layout(
        xaxis_title='Time (ms)',
        yaxis_title='Ion Channel',
        yaxis_range=[0, 1],
        plot_bgcolor='#0d1421',
        paper_bgcolor='#1a1a2e',
        font_color='white',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=50, r=20, t=50, b=40)
    )
    return fig


def create_raster_plot(state, last_n=50):
    """
    creates an empty raster plot to visualize neuron spiking activity.
    
    parameters:
        state: the application state object.
        last_n (int): the number of recent spikes to display. this parameter is conceptually set here but implemented in the `run_simulation` loop.
    
    returns:
        go.figure: an empty plotly figure object configured for the raster plot data.
    """
    fig = go.Figure()
    # excitatory neurons
    fig.add_trace(go.Scattergl(
        x=[], y=[], mode='markers', name='excitatory spike',
        marker=dict(color='green', size=5, symbol='line-ns-open')
    ))
    # inhibitory neurons
    fig.add_trace(go.Scattergl(
        x=[], y=[], mode='markers', name='inhibitory spike',
        marker=dict(color='red', size=6, symbol='line-ns-open')
    ))
    fig.update_layout(
        xaxis_title='Time (ms)',
        yaxis_title='Neuron Spikes',
        plot_bgcolor='#0d1421',
        paper_bgcolor='#1a1a2e',
        font_color='white',
        yaxis=dict(range=[0, state.N_NEURONS]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=50, r=20, t=50, b=40)
    )
    return fig


def create_atp_plot(state, last_n=50):
    """
    creates an empty atp plot to visualize metabolic activity.
    
    parameters:
        state: the application state object.
        last_n (int): the number of recent atp levels to display. this parameter is conceptually set here but implemented in the `run_simulation` loop.
    
    returns:
        go.figure: an empty plotly figure object configured for the plot data.
    """
    fig = go.Figure()
    # levels
    fig.add_trace(go.Scattergl(
        x=[], y=[], mode='markers', name='atp level',
        marker=dict(color='blue', size=5, symbol='line-ns-open')
    ))
    # inhibitory neurons
    fig.update_layout(
        xaxis_title='Time (ms)',
        yaxis_title='ATP Level',
        plot_bgcolor='#0d1421',
        paper_bgcolor='#1a1a2e',
        font_color='white',
        yaxis=dict(range=[0, 10]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=50, r=20, t=50, b=40)
    )
    return fig


def create_energy_plot(state, last_n=50):
    """
    Creates a self-contained plot for visualizing the total estimated
    whole-brain energy consumption, represented by ionic current.
    """
    fig = go.Figure()
    fig.update_layout(
        xaxis_title='Time (ms)', 
        yaxis_title='Estimated Current',
        plot_bgcolor='#0d1421', 
        paper_bgcolor='#1a1a2e', 
        font_color='white',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        margin=dict(l=60, r=20, t=50, b=40)
    )
    fig.add_trace(go.Scattergl(x=[], y=[], mode='lines', name='Whole Brain (est.)'))
    return fig


#endregion

#region UI event handling

def on_init(state):
    """initialization function for the taipy application."""
    try:
        with open("MemoryEmulator/help.txt", "r", encoding="utf-8") as f:
            state.help_text = f.read()
            state.help_available = True
    except:
        pass

def menu_action(state, id, payload):
    """
    handles actions from the user menu (e.g., start, reset).
    
    parameters:
        state: the taipy state object.
        id (str): the id of the control that triggered the action.
        payload (dict): the payload containing action details.
    """
    if payload["args"][0] == "start":
        state.show_progress = True
        state.refresh("show_progress")
        state.intro_visible = False
        state.refresh("intro_visible")
        state.simulation_progress = 0
        state.refresh("simulation_progress")
        state.simulation_running = True
        state.N_PROCESSING_NEURONS = state.N_NEURONS - state.N_INPUT_NEURONS
        state.N_EXCITATORY = int(state.N_PROCESSING_NEURONS * state.EXCITATORY_RATIO)
        state.N_INHIBITORY = state.N_PROCESSING_NEURONS - state.N_EXCITATORY
        state.NEURONS_PER_LAYER = state.N_PROCESSING_NEURONS // state.LAYERS
        state.self_similarity = 0.0
        state.cross_similarity = 0.0
        state.separability_score = 0.0
        state.completion_accuracy = 0.0
        state.show_results = False
        inputs_to_test = create_spatiotemporal_patterns(state.PATTERN_COUNT, state.N_INPUT_NEURONS, state.NUM_ACTIVE_INPUT_BITS)
        network_neurons = create_network(state)
        state.simulation_progress = 0
        state.refresh("simulation_progress")
        state.visual_visible = True
        state.network_fig = go.Figure(layout=chart_layout)
        state.network_fig.update_layout()
        state.ion_channel_fig = create_ion_channel_plot()
        state.ion_channel_fig.update_layout()
        state.raster_plot_fig = create_raster_plot(state)
        state.raster_plot_fig.update_layout()
        state.atp_plot_fig = create_atp_plot(state)
        state.atp_plot_fig.update_layout()
        state.energy_plot_fig = create_energy_plot(state)
        state.energy_plot_fig.update_layout()
        for epoch in range(state.TRAINING_EPOCHS):
            training_patterns = list(inputs_to_test.items())
            random.shuffle(training_patterns)
            for i, (_, pattern_data) in enumerate(training_patterns):
                state.simulation_message = "Training network, Epoch " + str(epoch + 1) + " Pattern " + str(i+1)
                state.refresh("simulation_message")
                test_results = {}
                run_simulation(state, network_neurons, pattern_data['base'], training_mode=True, temporal_patterns=pattern_data['temporal'])
        test_results = {}
        training_patterns = list(inputs_to_test.items())
        for name, data in training_patterns:
            pattern = data['base']
            spikes = run_simulation(state, network_neurons, pattern, training_mode=False)
            test_results[name] = spikes
        state.simulation_message = "testing memory and recall performance..."
        state.refresh("simulation_message")
        evaluate_memory_performance(state=state, neurons=network_neurons,test_results=test_results,original_patterns=training_patterns)
        state.self_similarity = round(state.self_similarity, 2)
        state.cross_similarity = round(state.cross_similarity, 2)
        state.separability_score = round(state.separability_score, 2)
        state.completion_accuracy = round(state.completion_accuracy, 2)
        state.simulation_message = ""
        state.refresh("simulation_message")
        state.simulation_running = False
        state.show_progress = False
        state.show_results = True
        state.visual_visible = False
        state.refresh("visual_visible")
    if payload["args"][0] == "reset":
        state.simulation_running = False
        state.network_fig = go.Figure(layout=chart_layout)
        state.network_fig.update_layout()
        state.ion_channel_fig = go.Figure(layout=chart_layout)
        state.ion_channel_fig.update_layout()
        state.raster_plot_fig = go.Figure(layout=chart_layout)
        state.raster_plot_fig.update_layout()
        state.atp_plot_fig = go.Figure(layout=chart_layout)
        state.atp_plot_fig.update_layout()
        state.energy_plot_fig = go.Figure(layout=chart_layout)
        state.energy_plot_fig.update_layout()
        state.simulation_progress = 0
        state.visual_visible = False
        state.refresh("visual_visible")
        state.show_progress = False
        state.refresh("show_progress")
        state.simulation_message = ""
        state.refresh("simulation_message")
        state.self_similarity = 0.0
        state.cross_similarity = 0.0
        state.separability_score = 0.0
        state.completion_accuracy = 0.0
        state.show_results = False

#endregion

#region UI design

with tgb.Page() as page_main:
    with tgb.layout("0.2 1 0.4"):
        with tgb.part():
            tgb.menu(label = "Menu", lov = menu, on_action = menu_action)
        with tgb.part():
            with tgb.layout("1"):
                with tgb.part(reder="{intro_visible}"):
                    tgb.text("## Welcome to the Neural Memory Simulator.\n\n To start a simulation, click on the **S** (Start) button to the left. Network configuration options can be configured by using the **Options** pane to the right.", mode="markdown", class_name="center_text")
                with tgb.layout("1"):
                    with tgb.part(render="{show_progress}"):
                        tgb.progress(value="{simulation_progress}", linear=True)
                with tgb.layout("1"):
                    with tgb.part():
                        tgb.text(value="{simulation_message}")
                    with tgb.part(render="{show_results}"):
                        tgb.text(value="Average Self-Similarity: {self_similarity}")
                        tgb.text(value="Average Cross-Similarity: {cross_similarity}")
                        tgb.text(value="Separability Score: {separability_score}")
                        tgb.text(value="Average completion accuracy: {completion_accuracy}")
                with tgb.layout("1"):
                    with tgb.part(render="{visual_visible}"):
                        tgb.chart(figure="{network_fig}", height="500px")
                with tgb.layout("1 1 1 1", render="{visual_visible}"):
                    with tgb.part(render="{visual_visible}"):
                        tgb.chart(figure="{ion_channel_fig}", height="200px")
                    with tgb.part(render="{visual_visible}"):
                        tgb.chart(figure="{raster_plot_fig}", height="200px")
                    with tgb.part(render="{visual_visible}"):
                        tgb.chart(figure="{atp_plot_fig}", height="200px")
                    with tgb.part(render="{visual_visible}"):
                        tgb.chart(figure="{energy_plot_fig}", height="200px")
                with tgb.part(render="{help_available}"):
                    with tgb.expandable(title="Documentation", expanded=False):
                        tgb.text(value="{help_text}", mode="markdown")
        with tgb.part():
            with tgb.expandable(title="Options", expanded=False):
                with tgb.expandable(title="Input", expanded=False):
                    tgb.number(value="{PATTERN_COUNT}", label="Input Patterns", min=2, max=30)  
                    tgb.number(value="{N_INPUT_NEURONS}", label="Input Neurons", min=16, max=256)
                    tgb.number(value="{INPUT_CURRENT}", label="Input Current", min=100, max=900)
                    tgb.number(value="{INPUT_DURATION}", label="Input Duration (ms)", min=20, max=900)
                    tgb.number(value="{NUM_ACTIVE_INPUT_BITS}", label="Input Bits", min=20, max=60)
                with tgb.expandable(title="Network", expanded=False):
                    tgb.number(value="{N_NEURONS}", label="Neurons", min=500, max=2000)
                    tgb.number(value="{LAYERS}", label="Neural Layers", min=3, max=6)
                    tgb.number(value="{EXCITATORY_RATIO}", label="Excitatory Ratio", min=0.1, max=1.0)
                with tgb.expandable(title="Connectivity", expanded=False):
                    tgb.number(value="{STDP_WINDOW}", label="STDP Window", min=10, max=100)
                    tgb.number(value="{SYNAPTOGENESIS_THRESHOLD}", label="Synaptogenesis Threshold", min=0.1, max=0.9)
                    tgb.number(value="{PRUNING_THRESHOLD}", label="Pruning Threshold", min=10, max=100)
                    tgb.number(value="{SYNAPTOGENESIS_INTERVAL}", label="Synaptogenesis Interval", min=100, max=900)
                    tgb.number(value="{LOCAL_CONNECTIVITY_PROB}", label="Local Connectivity Probability", min=0.001, max=0.9)
                    tgb.number(value="{DISTANT_CONNECTIVITY_PROB}", label="Distant Connectivity Probability", min=0.001, max=0.9)
                    tgb.number(value="{LATERAL_INHIBITION_PROB}", label="Lateral Inhibition Probability", min=0.001, max=0.9)
                    tgb.number(value="{SYNAPTIC_WEIGHT_EXCITATORY}", label="Excitatory Weight", min=10, max=100)
                    tgb.number(value="{SYNAPTIC_WEIGHT_INHIBITORY}", label="Inhibitory Weight", min=10, max=100)
                with tgb.expandable(title="Simulation", expanded=False):
                    tgb.number(value="{SIMULATION_TIME}", label="Simulation Time (ms)", min=100, max=2000)
                    tgb.number(value="{DT}", label="Time Step (ms)", min=0.1, max=0.9)
                    tgb.number(value="{TRAINING_EPOCHS}", label="Training Epochs", min=1, max=50)
                    tgb.number(value="{ACTIVITY_WINDOW}", label="Activity Window", min=10.0, max=100.0)
                    tgb.number(value="{CPU_CORE_PERCENTAGE}", label="CPU Core Usage (%)", min=1, max=100)
                with tgb.expandable(title="Metabolism", expanded=False):
                    tgb.number(value="{BLOOD_GLUCOSE}", label="Blood Glucose (mM)", min=0.0, max=10.0)
                    tgb.number(value="{BLOOD_KETONES}", label="Blood Ketones (mM)", min=0.0, max=10.0)
                    tgb.text(value="GLUT1 Efficiency:")
                    tgb.slider(value="{GLUT1_EFFICIENCY}", label="GLUT1 Efficiency", min=0.0, max=1.0)
                    tgb.text(value="PDC Efficiency:")
                    tgb.slider(value="{PDC_EFFICIENCY}", label="PDC Efficiency", min=0.0, max=1.0)
                    tgb.text(value="MCT1 Efficiency:")
                    tgb.slider(value="{MCT1_EFFICIENCY}", label="MCT1 Efficiency", min=0.0, max=1.0)
                    tgb.text(value="Complex I Efficiency:")
                    tgb.slider(value="{COMPLEX_I_EFFICIENCY}", label="Complex I Efficiency", min=0.0, max=1.0)
                    tgb.text(value="Metabolic Scaling Alpha:")
                    tgb.slider(value="{METABOLIC_SCALING_ALPHA}", label="Metabolic Scaling Alpha", min=0.0, max=10.0)

if __name__ == "__main__":
    multiprocessing.freeze_support() # recommended for pyinstaller/cx_freeze
    pages = {"page_main": page_main}
    gui = Gui(pages=pages).run(title="neural memory simulator", dark_mode=True)

#endregion