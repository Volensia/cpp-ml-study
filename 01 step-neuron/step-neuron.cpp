#include <iostream>
#include <fstream>
#include <vector>
#include <stdexcept>
#include <string>
using namespace std;

struct logic_gates {
    vector<double> w;
    double b;
};
const logic_gates AND{ { .6, .6 }, -1 };
const logic_gates OR{ { 1.2, 1.2 }, -1 };
const logic_gates NOT{ { -1 }, 1 };

/* activation function :
H(z) = z > 0 ? 1 : 0 */
bool is_active(double z) {
    return z > 0;
}

void fail(const string& message) {
    cerr << "Error: " << message << endl;
    exit(1);
}

// dot product
double dot(const vector<double> &w, const vector<double> &x) {
    size_t size = w.size();
    if (size != x.size())
        fail("Cannot compute dot product: input vectors' size mismatch");
    
    double ans = 0;
    for (size_t i = 0; i < size; i++)
        ans += w[i] * x[i];
    return ans;
}

/* step neuron: (x = input, y = output; w = weight, b = bias)
y = H(w→ · x→ + b) */
bool step_neuron(const vector<double> &w, const vector<double> &x, double b) {
    return is_active(dot(w, x) + b);
}

bool testing(const string& file_name, const logic_gates& operation) {
    ifstream test_data(file_name);
    if (!test_data.is_open())
        fail("cannot open " + file_name);

    int n, xn;
    if (!(test_data >> n >> xn))
        fail("cannot find n");

    vector<double> x(xn); bool y;
    int error = 0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < xn; j++)
            if (!(test_data >> x[j]))
                fail("cannot find test #" + to_string(i + 1) + ".x[" + to_string(j + 1) + "]");
        if (!(test_data >> y))
            fail("cannot find test #" + to_string(i + 1) + ".y");
        bool result = step_neuron(operation.w, x, operation.b);
        if (result != y) {
            cout << "Error: #" << i + 1 << " returned " << result << " instead of " << y << endl;
            error++;
        }
    }
    test_data.close();

    cout << file_name << " finished; error count: " << error << endl;
    return !error;
}

int main() {
    bool success = testing("test_data_and.txt", AND);
    success = testing("test_data_or.txt", OR) && success;
    success = testing("test_data_not.txt", NOT) && success;
    return !success;
}
