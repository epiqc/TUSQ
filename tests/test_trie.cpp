#include "trie.hpp"

#include <CUnit/Basic.h>
#include <CUnit/CUnit.h>

#include <random>
#include <string>
#include <vector>
#include <iostream>

/**
 * @brief Generates random words, inserts them into a Trie, and verifies frequency counts.
 *
 * This test:
 * - Uses a Mersenne Twister engine to generate random lowercase words.
 * - Inserts each word into a Trie.
 * - Tracks expected frequencies using a map.
 * - Traverses the Trie to collect observed word frequencies.
 * - Asserts that expected and actual frequencies match.
 */
void test_trie_random_word_generation_frequency_check(void) {
    Trie<char> trie;
    std::map<std::string, int> expected_counts;

    int const NUM_WORDS = 100;
    int const MAX_LEN = 6;
    int const MAX_FREQ = 100;
    const std::string charset = "abcdefghijklmnopqrstuvwxyz";

    // Set up random generator using mt19937
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> len_dist(1, MAX_LEN);
    std::uniform_int_distribution<> freq_dist(1, MAX_FREQ);
    std::uniform_int_distribution<> char_dist(0, static_cast<int>(charset.size() - 1));


    // Generate and insert random words into the Trie
    for (int i = 0; i < NUM_WORDS; ++i) {
        int len = len_dist(gen);
        std::string word;
        std::vector<char> chars;
        int freq = freq_dist(gen);

        for (int j = 0; j < len; ++j) {
            char c = charset[char_dist(gen)];
            word += c;
            expected_counts[word] += freq;
            chars.push_back(c);
        }
        trie.add_trie_word(chars, freq);
    }

    // Traverse the Trie and reconstruct words
    std::map<std::string, int> actual_counts;
    std::vector<char> current;

    /**
     * @brief Callback for Trie traversal that reconstructs words.
     *
     * Adds or removes characters from the current word vector,
     * and records full words during upward traversal.
     *
     * @param c The current character.
     * @param is_down True if traversing downward; false if upward.
     */
    std::function<void(char, std::size_t, bool, bool)> callback = [&](char c, std::size_t freq, bool is_down, bool is_leaf) {
        if (is_down) {
            current.push_back(c);
        } else {
            std::string word(current.begin(), current.end());
            actual_counts[word] += freq;
            current.pop_back();
        }
    };

    trie.trie_traverse(callback);

    // Validate frequency map
    for (const auto& [word, count] : expected_counts) {
        if (actual_counts[word] != count) {
            std::cerr << "Got " << count << " expected " << actual_counts[word] << "\n";
        }
        CU_ASSERT_EQUAL(actual_counts[word], count);
    }
}


/**
 * @brief Sample callback function to test trie traversal
 * 
 * This function is called during the traversal of the trie to verify that
 * the correct values are visited during the traversal process.
 *
 * @param val Value currently being traversed in the trie.
 * @param going_down True if descending into the trie, false if ascending.
 */
void test_callback(int val, bool going_down) {
    if (going_down) {
        printf("Descending to: %d\n", val);
    } else {
        printf("Ascending from: %d\n", val);
    }
}

/**
 * @brief Test adding a single word to the trie.
 * 
 * This test ensures that when a word is added to the trie, it is properly
 * inserted, and we can verify the presence of the word by traversing the trie.
 */
void test_add_word_single() {
    Trie<char> trie;
    std::vector<char> word = {'a', 'b', 'c'};
    
    trie.add_trie_word(word);
    
    // Use traversal to verify the word was added
    bool found = false;
    std::function<void(char, std::size_t, bool, bool)> callback_func = [&](char val, std::size_t freq, bool going_down, bool is_leaf) {
        if (!going_down && val == 'c') {
            found = true;
        }
    };
    trie.trie_traverse(callback_func);
    
    CU_ASSERT_TRUE(found); /**< Ensure the word is in the trie */
}

/**
 * @brief Test traversing the trie with a callback function.
 * 
 * This test ensures that the traversal function correctly invokes the 
 * callback while traversing down and up the trie.
 */
void test_traverse_callback() {
    Trie<char> trie;
    trie.add_trie_word({'a', 'b', 'c'});
    trie.add_trie_word({'a', 'b', 'd'});
    
    // Traverse and check if the callback is called correctly
    bool callback_called = false;
    std::function<void(char, std::size_t, bool, bool)> callback_func = [&](char val, std::size_t freq, bool going_down, bool is_leaf) {
        if (going_down && val == 'b') {
            callback_called = true;  /**< Should hit 'b' as we go down */
        }
    };
    trie.trie_traverse(callback_func);
    
    CU_ASSERT_TRUE(callback_called); /**< Check if callback was invoked for 'b' */
}

/**
 * @brief Test adding multiple words and verify correct traversal.
 * 
 * This test adds two words with shared prefixes and ensures that both words
 * are correctly inserted and traversed in the trie.
 */
void test_add_multiple_words() {
    Trie<char> trie;
    std::vector<char> word1 = {'a', 'b', 'c'};
    std::vector<char> word2 = {'a', 'b', 'd'};
    
    trie.add_trie_word(word1);
    trie.add_trie_word(word2);
    
    // Check that both 'c' and 'd' exist in the trie
    bool c_found = false, d_found = false;
    std::function<void(char, std::size_t, bool, bool)> callback_func = [&](char val, std::size_t, bool going_down, bool is_leaf) {
        if (!going_down) {
            if (val == 'c') c_found = true;
            if (val == 'd') d_found = true;
        }
    };
    trie.trie_traverse(callback_func);
    
    CU_ASSERT_TRUE(c_found); /**< 'c' should be found */
    CU_ASSERT_TRUE(d_found); /**< 'd' should be found */
}

/**
 * @brief Test that adding an empty word doesn't break the trie.
 * 
 * This test ensures that adding an empty word to the trie does not cause any
 * issues or break the trie functionality.
 */
void test_add_empty_word() {
    Trie<char> trie;
    std::vector<char> empty_word = {};
    
    // Add an empty word (trie should handle this gracefully)
    trie.add_trie_word(empty_word);
    
    // Verify the trie still works after adding an empty word
    bool found_empty = false;
    // Callback func will never get called
    std::function<void(char, std::size_t, bool, bool)> callback_func = [&](char val, std::size_t freq, bool going_down, bool is_leaf) {
        if (!going_down) {
            found_empty = true;
        }
    };
    trie.trie_traverse(callback_func);
    
    CU_ASSERT_TRUE(!found_empty);
}

/**
 * @brief Test that traversal correctly handles word order.
 * 
 * This test ensures that words are traversed in the correct order based on
 * their insertion order in the trie.
 */
void test_traversal_order() {
    Trie<char> trie;
    std::vector<char> word1 = {'a', 'b', 'c'};
    std::vector<char> word2 = {'a', 'b', 'd'};
    
    trie.add_trie_word(word1);
    trie.add_trie_word(word2);
    
    std::vector<char> traversal_order;
    std::function<void(char, std::size_t, bool, bool)> callback_func = [&](char val, std::size_t freq, bool going_down, bool is_leaf) {
        if (going_down) {
            traversal_order.push_back(val);
        }
    };
    trie.trie_traverse(callback_func);
        
    CU_ASSERT_EQUAL(traversal_order.size(), 4);  /**< We should have 4 letters in the traversal */
    CU_ASSERT_EQUAL(traversal_order[0], 'a');    /**< The first character should be 'a' */
    CU_ASSERT_EQUAL(traversal_order[1], 'b');    /**< The second character should be 'b' */
    CU_ASSERT_EQUAL(traversal_order[2], 'c');    /**< The third character should be 'c' */
}

/**
 * @brief Test traversal with multiple callback invocations.
 * 
 * This test ensures that the traversal correctly invokes the callback for each
 * character in the trie during both descending and ascending phases of the traversal.
 */
void test_traversal_multiple_callback_calls() {
    Trie<char> trie;
    trie.add_trie_word({'a', 'b', 'c'});
    trie.add_trie_word({'a', 'b', 'd'});
    
    std::vector<char> traversal_results;
    std::function<void(char, std::size_t, bool, bool)> callback_func = [&](char val, std::size_t freq, bool going_down, bool is_leaf) {
        traversal_results.push_back(val);
    };
    trie.trie_traverse(callback_func);
          
    // Should have 8 elements in total, going up and down the trie
    CU_ASSERT_EQUAL(traversal_results.size(), 8);  

    // Check the traversal order
    CU_ASSERT_EQUAL(traversal_results[0], 'a');
    CU_ASSERT_EQUAL(traversal_results[1], 'b');
    CU_ASSERT_EQUAL(traversal_results[2], 'c');
    CU_ASSERT_EQUAL(traversal_results[3], 'c');
    CU_ASSERT_EQUAL(traversal_results[4], 'd');
    CU_ASSERT_EQUAL(traversal_results[5], 'd');
    CU_ASSERT_EQUAL(traversal_results[6], 'b');
    CU_ASSERT_EQUAL(traversal_results[7], 'a');
}

void test_trie_simple_concurrent_traversal() {
    Trie<char> trie;
    std::map<std::string, int> expected_counts;

    // Fixed words and frequencies
    std::vector<std::pair<std::string, int>> words = {
        {"apple", 3},
        // {"app", 2},
        // {"banana", 4},
        // {"band", 1},
        // {"bandana", 2},
        {"cat", 5}
    };

    // Insert words and record prefix counts
    for (const auto& [word, freq] : words) {
        std::vector<char> chars(word.begin(), word.end());
        std::string prefix;
        for (char c : chars) {
            prefix.push_back(c);
            expected_counts[prefix] += freq;
        }
        trie.add_trie_word(chars, freq);
    }

    // Single-threaded traversal results
    std::map<std::string, int> single_counts;
    std::vector<char> current;

    auto callback = [&](char c, std::size_t freq, bool is_down, bool is_leaf) {
        if (is_down) {
            current.push_back(c);
        } else {
            std::string word(current.begin(), current.end());
            single_counts[word] += freq;
            current.pop_back();
        }
    };
    Trie<char>::callback_func_t cb = std::move(callback);

    trie.trie_traverse(cb);

    // Multi-threaded traversal with 2 threads
    std::map<std::string, int> multi_counts;
    std::mutex map_mutex;

    struct ConcurrentCallback {
        std::map<std::string, int>& multi_counts;
        std::mutex& map_mutex;
        std::vector<char> local_stack;

        ConcurrentCallback(std::map<std::string, int>& ref_map, std::mutex& m) : multi_counts(ref_map), map_mutex(m) {}
        ConcurrentCallback(ConcurrentCallback const& other) : multi_counts(other.multi_counts), map_mutex(other.map_mutex), local_stack(other.local_stack) { }
        ConcurrentCallback(ConcurrentCallback&& other) : multi_counts(other.multi_counts), map_mutex(other.map_mutex) { }

        void operator()(char c, std::size_t freq, bool is_down, bool is_leaf) {
            if (is_down) {
                local_stack.push_back(c);
            } else {
                std::string word(local_stack.begin(), local_stack.end());
                {
                    std::lock_guard<std::mutex> lock(map_mutex);
                    multi_counts[word] += freq;
                }
                local_stack.pop_back();
            }
        }
    };

    ConcurrentCallback mt_callback(multi_counts, map_mutex);
    Trie<char>::callback_func_t cb_multi = std::move(mt_callback);

    trie.trie_traverse(cb_multi, 2);

    for (const auto& [word, count] : single_counts) {
        CU_ASSERT_EQUAL(multi_counts[word], count);
    }
}

/**
 * @brief Test that multithreaded and single-threaded traversals yield the same result.
 *
 * This test:
 * - Inserts a number of random words into the Trie.
 * - Performs a single-threaded traversal and records word frequencies.
 * - Performs a multithreaded traversal with a randomly chosen number of threads.
 * - Compares the results from both traversals to ensure correctness.
 */
void test_trie_single_vs_concurrent_traversal() {
    Trie<char> trie;
    std::map<std::string, int> expected_counts;

    const int NUM_WORDS = 100;
    const int MAX_LEN = 6;
    const int MAX_FREQ = 100;
    const std::string charset = "abcdefghijklmnopqrstuvwxyz";

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> len_dist(1, MAX_LEN);
    std::uniform_int_distribution<> freq_dist(1, MAX_FREQ);
    std::uniform_int_distribution<> char_dist(0, static_cast<int>(charset.size() - 1));
    std::uniform_int_distribution<> thread_dist(2, 8); // Pick between 2 and 8 threads

    for (int i = 0; i < NUM_WORDS; ++i) {
        int len = len_dist(gen);
        std::string word;
        std::vector<char> chars;
        int freq = freq_dist(gen);

        for (int j = 0; j < len; ++j) {
            char c = charset[char_dist(gen)];
            word += c;
            expected_counts[word] += freq;
            chars.push_back(c);
        }
        trie.add_trie_word(chars, freq);
    }

    // Single-threaded traversal
    std::map<std::string, int> single_counts;
    std::vector<char> current;

    std::function<void(char, std::size_t, bool, bool)> callback = [&](char c, std::size_t freq, bool is_down, bool is_leaf) {
        if (is_down) {
            current.push_back(c);
        } else {
            std::string word(current.begin(), current.end());
            single_counts[word] += freq;
            current.pop_back();
        }
    };
    Trie<char>::callback_func_t cb = std::move(callback);

    trie.trie_traverse(cb);

    // Multithreaded traversal
    std::map<std::string, int> multi_counts;
    std::mutex map_mutex;

    struct ConcurrentCallback {
        std::map<std::string, int>& multi_counts;
        std::mutex& map_mutex;
        std::vector<char> local_stack;

        ConcurrentCallback(std::map<std::string, int>& ref_map, std::mutex& m) : multi_counts(ref_map), map_mutex(m) {}
        ConcurrentCallback(ConcurrentCallback const& other) : multi_counts(other.multi_counts), map_mutex(other.map_mutex), local_stack(other.local_stack) {}
        ConcurrentCallback(ConcurrentCallback&& other) : multi_counts(other.multi_counts), map_mutex(other.map_mutex) { }

        void operator()(char c, std::size_t freq, bool is_down, bool is_leaf) {
            if (is_down) {
                local_stack.push_back(c);
            } else {
                std::string word(local_stack.begin(), local_stack.end());
                {
                    std::lock_guard<std::mutex> lock(map_mutex);
                    multi_counts[word] += freq;
                }
                local_stack.pop_back();
            }
        }
    };

    ConcurrentCallback mt_callback(multi_counts, map_mutex);

    int n_threads = thread_dist(gen);
    Trie<char>::callback_func_t cb_multi = std::move(mt_callback);
    trie.trie_traverse(cb_multi, n_threads);

    for (const auto& [word, count] : single_counts) {
        CU_ASSERT_EQUAL(multi_counts[word], count);
    }
}

void test_trie_merge_functionality_simple() {
    Trie<char> trie1;
    Trie<char> trie2;

    std::map<std::string, int> expected;

    // First trie: adds "cat" with freq 2, "car" with freq 3
    {
        std::string word1 = "cat";
        std::string word2 = "car";
        for (std::size_t i = 1; i <= word1.size(); ++i) {
            expected[word1.substr(0, i)] += 2;
        }

        for (std::size_t i = 1; i <= word2.size(); ++i) {
            expected[word2.substr(0, i)] += 3;
        }

        trie1.add_trie_word({'c', 'a', 't'}, 2);
        trie1.add_trie_word({'c', 'a', 'r'}, 3);
    }

    // Second trie: adds "dog" with freq 4, "car" with freq 1 (conflict)
    {
        std::string word1 = "dog";
        std::string word2 = "car";
        for (std::size_t i = 1; i <= word1.size(); ++i) {
            expected[word1.substr(0, i)] += 4;
        }

        for (std::size_t i = 1; i <= word2.size(); ++i) {
            expected[word2.substr(0, i)] += 1;
        }

        trie2.add_trie_word({'d', 'o', 'g'}, 4);
        trie2.add_trie_word({'c', 'a', 'r'}, 1);
    }

    trie1.merge_from(trie2);

    std::map<std::string, int> actual;
    std::vector<char> path;

    std::function<void(char, std::size_t, bool, bool)> cb = [&](char c, std::size_t freq, bool is_down, bool is_leaf) {
        if (is_down) {
            path.push_back(c);
        } else {
            std::string word(path.begin(), path.end());
            // std::cerr << word << " " << freq << "\n";
            actual[word] += freq;
            path.pop_back();
        }
    };

    trie1.trie_traverse(cb);

    for (const auto& [word, expected_freq] : expected) {
        CU_ASSERT_EQUAL(actual[word], expected_freq);
    }
}

void test_trie_num_nodes_empty() {
    Trie<char> trie;
    CU_ASSERT_EQUAL(trie.get_num_nodes(), 0);
}

void test_trie_num_nodes_single_word() {
    Trie<char> trie;
    trie.add_trie_word({'a', 'b', 'c'});
    CU_ASSERT_EQUAL(trie.get_num_nodes(), 3);
}

void test_trie_num_nodes_shared_prefix() {
    Trie<char> trie;
    trie.add_trie_word({'a', 'b', 'c'});
    trie.add_trie_word({'a', 'b', 'd'});
    CU_ASSERT_EQUAL(trie.get_num_nodes(), 4);
}

void test_trie_num_nodes_disjoint_words() {
    Trie<char> trie;
    trie.add_trie_word({'c', 'a', 't'});
    trie.add_trie_word({'d', 'o', 'g'});
    CU_ASSERT_EQUAL(trie.get_num_nodes(), 6);
}


/**
 * @brief Main function to run the tests.
 * 
 * This function initializes the CUnit registry, adds test cases to the suite,
 * and runs all the tests.
 * 
 * @return int The error code, if any, from running the tests.
 */
int main() {
    if (CUE_SUCCESS != CU_initialize_registry()) {
        return CU_get_error();
    }

    CU_pSuite pSuite = CU_add_suite("Trie Test Suite", 0, 0);
    if (nullptr == pSuite) {
        CU_cleanup_registry();
        return CU_get_error();
    }

    // Add the test cases to the suite
    if (nullptr == CU_add_test(pSuite, "Test add single word", test_add_word_single) ||
        nullptr == CU_add_test(pSuite, "Test traverse callback", test_traverse_callback) ||
        nullptr == CU_add_test(pSuite, "Test add multiple words", test_add_multiple_words) ||
        nullptr == CU_add_test(pSuite, "Test add empty word", test_add_empty_word) ||
        nullptr == CU_add_test(pSuite, "Test traversal order", test_traversal_order) ||
        nullptr == CU_add_test(pSuite, "Test multiple callback calls", test_traversal_multiple_callback_calls) || 
        nullptr == CU_add_test(pSuite, "Test random word generation", test_trie_random_word_generation_frequency_check) ||
        nullptr == CU_add_test(pSuite, "Test simple concurrent", test_trie_simple_concurrent_traversal) ||
        nullptr == CU_add_test(pSuite, "Test concurrent correctness", test_trie_single_vs_concurrent_traversal) || 
        nullptr == CU_add_test(pSuite, "Test trie merging functionality", test_trie_merge_functionality_simple) || 
        nullptr == CU_add_test(pSuite, "Test get_num_nodes empty", test_trie_num_nodes_empty) ||
        nullptr == CU_add_test(pSuite, "Test get_num_nodes single word", test_trie_num_nodes_single_word) ||
        nullptr == CU_add_test(pSuite, "Test get_num_nodes shared prefix", test_trie_num_nodes_shared_prefix) ||
        nullptr == CU_add_test(pSuite, "Test get_num_nodes disjoint words", test_trie_num_nodes_disjoint_words)
    ) {
        CU_cleanup_registry();
        return CU_get_error();
    }

    // Run all tests
    CU_basic_set_mode(CU_BasicRunMode::CU_BRM_VERBOSE);
    CU_basic_run_tests();
    CU_cleanup_registry();

    return CU_get_error();
}
