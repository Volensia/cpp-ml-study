#pragma once
#include <vector>

struct step_neuron {
    vector<double> w; // weight
    double b = 0; // bias
};
ostream& operator<<(ostream& os, const step_neuron& n);

struct training_data {
    string name;
    int n = 0, nx = 0; // n = size of data, nx = size of the step neuron input
    vector<vector<double>> xs; // step neuron input vectors (plural of x)
    vector<bool> ys; // expected output (plural of y)

    step_neuron neuron;
    int epochs = 0;
};
/* does NOT print variables "neuron" and "epochs"; ends with new line */
ostream& operator<<(ostream& os, const training_data& d);

/* loads training data by file name */
training_data load_training_data(const string& file_name, bool debug = false);

/* returns whether learning was successful for training data #i, given the epoch limit */
bool training_loop(training_data& d, double eta = 1, int max_epochs = SHRT_MAX, bool debug = false);