#pragma once
#include <iostream>
#include <string>
#include <vector>
#include <climits>

struct neuron {
    std::vector<double> w; // weight
    double b = 0; // bias
};
std::ostream& operator<<(std::ostream& os, const neuron& n);

struct training_data {
    std::string name;
    size_t n = 0, nx = 0; // n = size of data, nx = size of the neuron input
    std::vector<std::vector<double>> xs; // neuron input vectors (plural of x)
    std::vector<double> ys; // expected output (plural of y)

    neuron training_neuron;
    int epochs = 0;
};
/* does NOT print variables "training_neuron" and "epochs"; ends with new line */
std::ostream& operator<<(std::ostream& os, const training_data& d);

/* loads training data by file name */
training_data load_training_data(const std::string& file_name, bool debug = false);

/* returns whether learning was successful for the training data, given the epoch limit */
bool training_loop(training_data& d, double eta = 1, int max_epochs = SHRT_MAX, bool debug = false);