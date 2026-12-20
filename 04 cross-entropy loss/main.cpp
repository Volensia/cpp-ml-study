#include "training.h"

#include <iostream>
#include <vector>
#include <string>
#include <stdexcept>
using namespace std;

int main() {
    vector<string> file_names = {
        //"y=2x+1.txt",
        //"y = 3x_1 - 2x_2 + 5.txt",
        "y = 3x^2 + 5x + 2.txt",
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
            success = training_loop(training_dataset[i],
                /*eta*/.01, /*min_error*/1e-6, /*max_epoch*/10000, /*debug*/false, true);
        }
        catch (const runtime_error& e) {
            cerr << e.what();
            return 1;
        }
        cout << training_dataset[i].name << ": training " << (success ? "completed" : "incomplete")
            << " after " << training_dataset[i].epochs << " epochs; final weights: " << endl;
        cout << training_dataset[i].training_neuron << "\n\n";
    }
}
