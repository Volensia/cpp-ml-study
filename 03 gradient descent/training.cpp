#include "training.h"

#include <iostream>
#include <fstream>
#include <string>
#include <numeric>
#include <vector>
#include <stdexcept>
using namespace std;

/* cout << neuron */
ostream& operator<<(ostream& os, const neuron& n) {
    os << "{ ";
    for (double i : n.w) {
        os << i << ' ';
    }
    os << "} " << n.b;
    return os;
}

/* cout << training_data
    does NOT print variables "neuron" and "epochs"; ends with new line */
ostream& operator<<(ostream& os, const training_data& d) {
    os << d.name << ' ' << d.n << ' ' << d.nx << ' ' << endl;
    for (size_t i = 0; i < d.n; i++) {
        os << "{ ";
        for (double xi : d.xs[i])
            os << xi << ' ';
        os << "} " << d.ys[i] << endl;
    }
    return os;
}

training_data load_training_data(const string& file_name, bool debug) {
    ifstream test_data("tests/" + file_name);
    if (!test_data.is_open())
        throw runtime_error("Cannot open " + file_name);

    training_data d;
    if (!(test_data >> d.n >> d.nx))
        throw runtime_error("Cannot find n");
    d.name = file_name;

    for (size_t i = 0; i < d.n; i++) {
        vector<double> x; double y; double xin;
        for (size_t i2 = 0; i2 < d.nx; i2++) {
            if (!(test_data >> xin))
                throw runtime_error("Cannot find test #" + to_string(i + 1) + ".x[" + to_string(i2 + 1) + "]");
            x.push_back(xin);
        }
        d.xs.push_back(x);
        if (!(test_data >> y))
            throw runtime_error("Cannot find test #" + to_string(i + 1) + ".y");
        d.ys.push_back(y);
    }
    test_data.close();

    vector<double> w(d.nx, 0);
    d.training_neuron.w = w;
    cout << "Training data loaded: " << file_name << endl;
    if (debug)
        cout << d;
    return d;
}

/* neuron: (x = input, y = output; w = weight, b = bias)
    ŷ = w→ · x→ + b;
   learning rule: (ŷ = perceptron prediction, e = error, η = learning rate)
    e = y - ŷ
   returns: e
*/
static double training_step(neuron& n, const vector<double>& x, double y, bool debug = false) {
    // ŷ = w→ · x→ + b;
    double prediction = inner_product(n.w.begin(), n.w.end(), x.begin(), n.b);
    double e = y - prediction;

    if (debug) {
        cout << "Input: { ";
        for (double i : x)
            cout << i << ' ';
        cout << "}" << endl << "Expected " << y << ", predicted " << prediction;
        cout << ", error " << e << endl;
    }
    return e;
}

/* TODO
*/
bool training_loop(training_data &d, double eta, int max_epochs, bool debug) {
    if (d.training_neuron.w.size() != d.nx)
        throw runtime_error("Training weights and input vectors sizes mismatch for " + d.name);
    if (d.n <= 0)
        throw runtime_error("Training data size <= 0");

    // one loop = one epoch
    while (max_epochs-- > 0) {
        d.epochs++;
        if (debug) cout << "Epochs left: " << max_epochs << endl;

        vector<double> errors, weighted_errors; // size n and nx respectively
        double l = 0, error_sum = 0; // l: mean squared error; error_sum: simple sum of errors
        for (size_t i2 = 0; i2 < d.n; i2++) {
            double e = training_step(d.training_neuron, d.xs[i2], d.ys[i2], debug);
            errors.push_back(e);
            l += e * e;
            error_sum += e;
            for (size_t i = 0; i < d.nx; i++) { // find weighted error for each neuron input weight
                double error_product = e * d.xs[i2][i];
                if (weighted_errors.size() < d.nx)
                    weighted_errors.push_back(error_product);
                else
                    weighted_errors[i] += error_product;
            }
        }
        l /= d.n;
        if (l == 0)
            return true; // stop training

        // update neuron through gradient descent
        for (size_t i = 0; i < d.nx; i++) {
            d.training_neuron.w[i] += eta * weighted_errors[i] * (2.0 / d.n);
        }
        d.training_neuron.b += eta * error_sum * (2.0 / d.n);
        if (debug) cout << "Updated neuron: " << d.training_neuron << endl;
    }
    return false;
}