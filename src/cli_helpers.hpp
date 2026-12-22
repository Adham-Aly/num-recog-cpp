#pragma once

#include <cstddef>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mnist.hpp"

using Args = std::vector<std::string>;

/*
this function finds the number that comes after whatever flag "--name" that I pass into it.
For example: for "--test 67", the number this function returns is "67".
It loops through the args, and stops at the first match - returning a fallback if it can't
find a match.
*/
inline double option(const Args& args, const std::string& name, double fallback) {
    for (std::size_t i = 0; i + 1 < args.size(); i++) {
        if (args[i] != "--" + name) continue;

        double value = 0.0;
        try {
            value = std::stod(args[i + 1]);

        } catch (const std::exception&) {
            throw std::runtime_error("--" + name + " expects a number, got \"" + args[i + 1] + "\"");
        }

        if (value < 0) throw std::runtime_error("--" + name + " must not be negative!");

        return value;
    }

    return fallback;
}

// makes the code process the "--index" flag and the value passed to it.
inline std::size_t process_index_flag(const Args& args, std::size_t size) {
    const double index = option(args, "index", 0);

    if (index >= static_cast<double>(size))
        throw std::runtime_error("--index must be between 0 and " + std::to_string(size - 1));

    return static_cast<std::size_t>(index);
}

const std::string DataDir = "data"; // where the four EMNIST files live relative to root
const std::string TrainPrefix = "emnist-balanced-train"; // file names start with this

/*
 * The character that each label stands for. Labels are just indices from 0 to 46, so the
 * character for a label is LabelChars[label]. This is the same as emnist-balanced-mapping.txt:
 * 0-9 are the digits, 10-35 are A-Z, and 36-46 are the lowercase letters that look different
 * from their uppercase (the rest got merged in with their uppercase, like c and C).
 */
const std::string LabelChars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt";

// Processes the "show" command, after which it then expects an "--index [N]" to be passed
// afterwards.
inline int cmd_show(const Args& args) {
    const Dataset train = load_mnist(DataDir, TrainPrefix);
    const std::size_t index = process_index_flag(args, train.size());

    std::cout << "Loaded " << train.size() << " training images of "
              << train.rows << "x" << train.cols << " pixels.\n";

    std::cout << "Image #" << index << " is labelled '" << LabelChars[train.labels[index]]
              << "' (label " << train.labels[index] << "):\n";

    print_digit(train.images[index], train.rows, train.cols);
    return 0;
}
