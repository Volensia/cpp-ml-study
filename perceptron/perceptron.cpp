#include <iostream>
#include <fstream>
#include <string>
#include <numeric>
#include <vector>
#include <climits>
using namespace std;

struct step_neuron {
    vector<double> w; // weight
    double b = 0; // bias
};
ostream& operator<<(ostream& os, const step_neuron& n) {
    os << "{ ";
    for (double i : n.w) {
        os << i << ' ';
    }
    os << "} " << n.b;
    return os;
}

struct training_data {
    string name;
    int n = 0, nx = 0; // n = size of data, nx = size of the step neuron input
    vector<vector<double>> xs; // step neuron input vectors (plural of x)
    vector<bool> ys; // expected output (plural of y)

    step_neuron neuron;
    int epochs = 0;
};
vector<training_data> training_dataset;
/* does NOT print variables "neuron" and "epochs"; ends with new line */
ostream& operator<<(ostream& os, const training_data& d) {
    os << d.name << ' ' << d.n << ' ' << d.nx << ' ' << endl;
    for (int i = 0; i < d.n; i++) {
        os << "{ ";
        for (double xi : d.xs[i])
            os << xi << ' ';
        os << "} " << d.ys[i] << endl;
    }
    return os;
}

/* prints error message and stops the program */
void fail(const string& message) {
    cerr << "Error: " << message << endl;
    exit(1);
}

void load_training_data(const string& file_name, bool debug = false) {
    ifstream test_data("tests/" + file_name);
    if (!test_data.is_open())
        fail("Cannot open " + file_name);

    training_data d;
    if (!(test_data >> d.n >> d.nx))
        fail("Cannot find n");
    d.name = file_name;

    for (int i = 0; i < d.n; i++) {
        vector<double> x; bool y; double xin;
        for (int i2 = 0; i2 < d.nx; i2++) {
            if (!(test_data >> xin))
                fail("Cannot find test #" + to_string(i + 1) + ".x[" + to_string(i2 + 1) + "]");
            x.push_back(xin);
        }
        d.xs.push_back(x);
        if (!(test_data >> y))
            fail("Cannot find test #" + to_string(i + 1) + ".y");
        d.ys.push_back(y);
    }
    test_data.close();

    vector<double> w(d.nx, 0);
    d.neuron.w = w;
    training_dataset.push_back(d);
    cout << "Training data loaded: " << file_name << endl;

    if (debug) {
        size_t i = training_dataset.size() - 1;
        cout << training_dataset[i];
    }
}

/* step neuron: (x = input, y = output; w = weight, b = bias)
    y = H(w→ · x→ + b);
   activation function :
    H(z) = z > 0 ? 1 : 0
   learning rule: (ŷ = perceptron prediction, e = error, η = learning rate)
    e = y - ŷ
    w_i += e * η * x_i
    b += e * η
   returns: e
*/
int training_step(step_neuron& n, const vector<double>& x, bool y, double eta, bool debug = false) {
    bool prediction = inner_product(n.w.begin(), n.w.end(), x.begin(), n.b) > 0;
    int e = int(y) - prediction;
    size_t size = n.w.size();
    for (int i = 0; i < size; i++)
        n.w[i] += e * eta * x[i];
    n.b += e * eta;

    if (debug) {
        cout << "Input: { ";
        for (double i : x)
            cout << i << ' ';
        cout << "}" << endl << "Expected " << y << ", predicted " << prediction;
        cout << ", error " << e << endl;
    }
    return e;
}

/* returns whether learning was successful for training data #i, given the epoch limit */
bool training_loop(int i = 0, double eta = 1, int max_epochs = SHRT_MAX, bool debug = false) {
    training_data *d = &training_dataset[i];
    if (d->neuron.w.size() != d->nx)
        fail("Training weights and input vectors sizes mismatch for " + d->name);

    // one loop = one epoch
    while (max_epochs-- > 0) {
        d->epochs++;
        if (debug) cout << "Epochs left: " << max_epochs << endl;
        bool success = true; int e;
        for (int i2 = 0; i2 < d->n; i2++) {
            e = training_step(d->neuron, d->xs[i2], d->ys[i2], eta, debug);
            success &= (e == 0);
        }
        if (debug) cout << "Updated step neuron: " << d->neuron << endl;
        if (success)
            return true;
    }
    return false;
}

int main() {
    // load data
    load_training_data("test_data_and.txt");
    load_training_data("test_data_or.txt");
    load_training_data("test_data_not.txt");
    load_training_data("test_data_xor.txt");
    cout << endl;

    // training
    size_t n = training_dataset.size();
    for (int i = 0; i < n; i++) {
        bool debug = (i == 3); // debug XOR
        bool success = training_loop(i, 1, 20, debug);
        cout << training_dataset[i].name << ": training " << (success ? "succeeded" : "failed")
            << " after " << training_dataset[i].epochs << " epochs; final weights: " << endl;
        cout << training_dataset[i].neuron << "\n\n";
    }
}
