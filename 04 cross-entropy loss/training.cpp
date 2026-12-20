#include "training.h"

#include <iostream>
#include <fstream>
#include <string>
#include <numeric>
#include <algorithm>
#include <vector>
#include <cstdlib>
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


/* verifies the gradient from solving the partial derivative by taking a tiny step h at weight i
* (bias is represented by i = d.nx)
*/
static bool test_gradient(training_data& d, size_t i, double ans, bool debug = false, double h = 1e-5, double threshold = 1e-6) {
    if (i > d.nx) // invalid argument
        return false;

    double plus, minus;
    if (i == d.nx) {
        double ref = d.training_neuron.b;
        d.training_neuron.b = ref + h;
        plus = training_step(d);
        d.training_neuron.b = ref - h;
        minus = training_step(d);
        d.training_neuron.b = ref;
    }
    else {
        double ref = d.training_neuron.w[i];
        d.training_neuron.w[i] = ref + h;
        plus = training_step(d);
        d.training_neuron.w[i] = ref - h;
        minus = training_step(d);
        d.training_neuron.w[i] = ref;
    }
    
    double diff = (plus - minus) / (h * 2);
    if (debug) cout << "Gradient test: " << diff << "(" << plus << "-" << minus << ")"
        << ", expected: " << ans << endl;

    double comp = max(abs(diff), abs(ans));
    return abs(diff - ans) < 1e-10 || abs((diff - ans) / comp) < threshold;
}

/* neuron: (x = input, y = output; w = weight, b = bias)
    ŷ = w→ · x→ + b;
   learning rule: (ŷ = prediction, e = error)
    e = ŷ - y
   returns: mean squared error
    L = 1/n * Σ(e^2)

* L = loss, n = size of training data, η = learning rate
* update rule:
*   w_i -= η * ∂L/∂w_i
*   b -= η * ∂L/∂b
* partial derivatives:
*   ∂L/∂w_i = 1/n (mean) * Σ(∂/∂w(e^2))
*           = 1/n * Σ(2e * ∂/∂w(w→ · x→ + b - y))
*           = 2/n (mean squared) * Σ(e * x_i)
*   ∂L/∂b = 2/n * Σ(e)
*/
double training_step(training_data& d, bool gradient_test, bool update, double eta, bool debug) {
    double l = 0, e, e_sum = 0;
    vector<double> e_weighted(d.nx, 0);

    for (size_t i2 = 0; i2 < d.n; i2++) {
        double prediction = inner_product(d.training_neuron.w.begin(), d.training_neuron.w.end(),
            d.xs[i2].begin(), d.training_neuron.b);
        e = prediction - d.ys[i2];
        if (debug) {
            cout << "Input: { ";
            for (double i : d.xs[i2])
                cout << i << ' ';
            cout << "}" << endl << "Expected " << d.ys[i2] << ", predicted " << prediction;
            cout << ", error " << e << endl;
        }
        l += e * e;

        // only calculate e_sum and e_weighted if needed
        if (update || gradient_test) {
            e_sum += e;
            for (size_t i = 0; i < d.nx; i++) { // find weighted error for each neuron input weight
                e_weighted[i] += e * d.xs[i2][i];
            }
        }
    }

    // update neuron through gradient descent / test gradient formula
    if (update || gradient_test) {
        double dl_db = e_sum * (2.0 / d.n);
        vector<double> w;
        if (gradient_test) {
            if (!test_gradient(d, d.nx, dl_db, debug)) {
                if (debug)
                    cout << "Gradient test failed at bias; file name: " << d.name << endl;
                else
                    throw runtime_error("Gradient test failed at bias; file name: " + d.name);
            }
        }
        for (size_t i = 0; i < d.nx; i++) {
            double dl_dw = e_weighted[i] * (2.0 / d.n);
            if (gradient_test) {
                if (!test_gradient(d, i, dl_dw, debug)) {
                    if (debug)
                        cout << "Gradient test failed at weight #" << i
                            << "; file name: " << d.name << endl;
                    else
                        throw runtime_error("Gradient test failed at weight #" + to_string(i)
                            + "; file name: " + d.name + "; epoch: " + to_string(d.epochs));
                }
            }
            if (update)
                w.push_back(d.training_neuron.w[i] - eta * dl_dw);
        }
        if (update) {
            d.training_neuron.w = w;
            d.training_neuron.b -= eta * dl_db;
            if (debug) cout << "Updated neuron: " << d.training_neuron << endl;
        }
    }

    return l / d.n;
}

bool training_loop(training_data& d, double eta, double min_error, int max_epochs, bool debug, bool gradient_test) {
    if (d.training_neuron.w.size() != d.nx)
        throw runtime_error("Training weights and input vectors sizes mismatch for " + d.name);
    if (d.n <= 0)
        throw runtime_error("Training data size <= 0");

    // one loop = one epoch
    while (max_epochs-- > 0) {
        d.epochs++;
        if (debug) cout << "Epochs left: " << max_epochs << endl;

        double l = training_step(d, gradient_test, true, eta, debug);
        if (l <= min_error) { // stop training
            if (!debug && gradient_test) cout << "Gradient test passed" << endl;
            return true;
        }
    }
    if (!debug && gradient_test) cout << "Gradient test passed" << endl;
    return false;
}