#include <iostream>
#include <vector>
#include <climits>
#include <stdexcept>
using namespace std;

#include "training.h"

vector<training_data> training_dataset;

int main() {
    vector<string> file_names = {
        "test_data_and.txt",
        "test_data_or.txt",
        "test_data_not.txt",
        "test_data_xor.txt",
    };

    // load data
    for (string i : file_names) {
        try {
            training_dataset.push_back(load_training_data(i));
        }
        catch(const runtime_error& e) {
            cerr << e.what();
            exit(0);
        }
    }
    cout << endl;

    // training
    size_t n = training_dataset.size();
    for (int i = 0; i < n; i++) {
        bool success = training_loop(training_dataset[i], 1, 20);
        cout << training_dataset[i].name << ": training " << (success ? "succeeded" : "failed")
            << " after " << training_dataset[i].epochs << " epochs; final weights: " << endl;
        cout << training_dataset[i].neuron << "\n\n";
    }
}
