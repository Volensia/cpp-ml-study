#include "training.h"

#include <iostream>
#include <vector>
#include <string>
#include <stdexcept>
using namespace std;

int main() {
    vector<string> file_names = {
        "test_data_and.txt",
        "test_data_or.txt",
        "test_data_not.txt",
        "test_data_xor.txt",
    };

    // load data
    vector<training_data> training_dataset;
    for (string i : file_names) {
        try {
            training_dataset.push_back(load_training_data(i));
        }
        catch(const runtime_error& e) {
            cerr << e.what();
            return 1;
        }
    }
    cout << endl;

    // training
    size_t n = training_dataset.size();
    for (size_t i = 0; i < n; i++) {
        bool success;
        try {
            success = training_loop(training_dataset[i], 1, 20);
        }
        catch (const runtime_error& e) {
            cerr << e.what();
            return 1;
        }
        cout << training_dataset[i].name << ": training " << (success ? "succeeded" : "failed")
            << " after " << training_dataset[i].epochs << " epochs; final weights: " << endl;
        cout << training_dataset[i].neuron << "\n\n";
    }
}
