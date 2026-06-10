#ifndef FAST_SIMULATOR_TRIE_HDR
#define FAST_SIMULATOR_TRIE_HDR

#include <memory>
#include <utility>
#include <vector>
#include <map>
#include <stack>
#include <functional>
#include <future>
#include <optional>
#include <queue>
#include <type_traits>
#include <iostream>

template <typename T>
class Trie{
    private:
        struct Node{
            bool is_sentinel;
            std::size_t frequency;
            std::map<T,std::unique_ptr<Node>> children;
            
            Node(bool is_sentinel) : is_sentinel(is_sentinel), frequency(1) {}

            /**
             * @brief Return true if this node has a child c_val, false otherwise.
             * @param c_val Key value to check if exists.
             * @returns true if key exists as child, false otherwise.
             */
            bool has_child(T c_val) const {
                return children.find(c_val) != children.end();
            }

            /**
             * @brief Add a child to the node.
             * @param c_val Key of the child to add.
             * @returns true if the child existed before. False if not.
             */
            bool add_child(T c_val, int frequency) {
                bool ret = has_child(c_val);
                if (ret) {
                    children[c_val]->frequency += frequency;
                } else {
                    children[c_val] = std::make_unique<Node>(false);
                    children[c_val]->frequency = frequency;
                }
                return ret;
            }

            void add_word_impl(std::vector<T> const& word, int idx, int frequency = 1) {
                // Reached the end of the word
                if (idx >= word.size()) {
                    return;
                }

                // Add child and now recursively call this function on the child nodes
                add_child(word[idx], frequency);
                children[word[idx]]->add_word_impl(word, idx+1, frequency);
            }

            /**
             * @brief Check if the node is a leaf or not.
             * @returns True if leaf.
             */
            bool is_leaf() const {
                return children.empty();
            }
        };
    public:
        
        /**
         * Constructor of the trie. We just have a root
         */
        Trie() {
            // Root will be a sentinel node
            root = std::make_unique<Node> (true);
        }

        /**
         * Trie is non-copyable, we don't ever need to copy it for now
         */
        Trie(Trie const& other) = delete;

        /**
         * Move constructor hands the root over to another trie
         */
        Trie(Trie&& other) : root(std::move(other.root)) {}

        /**
         * Copy Assignment operator is not required.
         */
        Trie& operator= (Trie const& other) = delete;

        /**
         * Move Assignment operator hands the root over to another trie.
         */
        Trie& operator= (Trie&& other) {
            root = std::move(other.root);
            return *this;
        }

        /**
         * @brief Clear the trie, removing all words.
        */
        void clear() {
            root = std::make_unique<Node>(true);
        }
        
        /**
         * Add a word to the trie. A word is basically a sequence of Ts. 
         * @param trie_word The word to be added to the trie
         */
        void add_trie_word(std::vector<T> const& trie_word, int frequency = 1) {
            root->add_word_impl(trie_word, 0, frequency);
        }

        // The second argument tells us whether the callback func
        // is called while going up or down the trie
        using callback_func_t = std::function<void(T, std::size_t, bool, bool)>;
        using initialization_func_t = std::function<void()>;

        /**
         * @brief Traverse the trie and call the callback_func in a visitor like fashion
         * This is a slightly unconventional traversal, suited for our very specific purposes. 
         * We want to call the callback function twice - once while going up the trie and once while going down
         * it. 
         * @param callback_func The callback_func argument has an argument to control whether we are calling while going up
         * or down the trie. It also takes a parameter checking whether we are at a leaf or not 
         * @param n_concurrent_subtrees Number of concurrent subtrees to use. Defaults to 1.
         * @param init_func Optional initialization function to use. Defaults to nullopt 
         */
        void trie_traverse(callback_func_t& callback_func, int n_concurrent_subtrees = 1, std::optional<initialization_func_t> init_func = std::nullopt) {
            if (n_concurrent_subtrees == 1) {
                trie_traversal_impl(root, std::ref(callback_func), init_func);
            } else {
                // We look for the level just above the one wider than n_concurrent_subtrees
                int target_level = spawn_depth(n_concurrent_subtrees) - 1;
                std::vector<std::future<void>> futures;
                trie_traversal_impl_parallel(root, callback_func, n_concurrent_subtrees - 1, init_func, target_level, futures);
                
                // Wait for all futures
                for (std::size_t i = 0; i < futures.size(); ++i) {
                    futures[i].get();
                }
            }
        }

        /**
         * @brief Merge another trie into this one.
         * @param other The other trie to merge into this one.
         */
        void merge_from(const Trie<T>& other) {
            merge_nodes(root.get(), other.root.get());
        }

        /**
         * @brief Get the total number of nodes in the trie (excluding the root sentinel node).
         * This function internally uses trie_traverse() to count nodes.
         * @returns The total number of nodes in the trie.
         */
        std::size_t get_num_nodes(int n_concurrent_subtrees = 1) {
            std::atomic<std::size_t> count{0};
            callback_func_t callback = [&](T, std::size_t, bool going_down, bool) {
                if (going_down) {
                    count.fetch_add(1, std::memory_order_relaxed);
                }
            };
            trie_traverse(callback, n_concurrent_subtrees);
            return count.load(std::memory_order_relaxed);
        }


    private:
        std::unique_ptr<Node> root;

        /**
         * @brief Driver function for trie_traversal
         * Call the function recursively on each element of the trie
         */
        void trie_traversal_impl(std::unique_ptr<Node> const& curr, callback_func_t callback_func, std::optional<initialization_func_t> init_func) {
            if (init_func.has_value()) {
                (init_func.value())();
            }
            if (curr->is_leaf()) {
                return;
            }
            for (auto const& p : curr->children) {
                T val = p.first;
                // We want to call two callback funcs, one while we push a new node, one while we pop it.
                callback_func(val, p.second->frequency, true, p.second->is_leaf());
                trie_traversal_impl(p.second, std::ref(callback_func), std::nullopt);
                // Now, call while we pop it. 
                callback_func(p.first, p.second->frequency, false, p.second->is_leaf());
            }
        }

        /**
         * Helper function to level-order traverse the trie, to determine the optimal level at which to branch out and create threads
         * @param target_width The depth at which the width of the trie is >= target_width
         * @returns The depth of the trie at which to spawn threads
         */
        int spawn_depth(int target_width) {
            std::queue<Node const*> q;
            q.push(root.get());
            int level = 0;

            while (!q.empty()) {
                int level_size = q.size();
                if (level_size >= target_width) {
                    return level;
                }

                for (int i = 0; i < level_size; ++i) {
                    Node const* const node = q.front();
                    q.pop();
                    for (const auto& pair : node->children) {
                        q.push(pair.second.get());
                    }
                }

                ++level;
            }
            return -1;
        }

        /**
         * @brief Parallel traversal of the trie on subtrees rooted at children of the root node.
         * 
         * This method launches parallel traversal tasks on up to `n_threads` children of the root node.
         * It calls the callback function for the edges from the root node to each chosen subtree 
         * (once when going down the edge before starting traversal, and once when going up after 
         * traversal completes). The traversal of each subtree runs concurrently in a separate async task.
         * 
         * This allows concurrent traversal of large subtrees without synchronization because 
         * subtrees are disjoint.
         * 
         * @param callback_func The callback function called during traversal.
         * It is invoked with three parameters:
         * - The key T of the edge traversed.
         * - The frequency of the child node.
         * - A boolean indicating direction: true for going down (push), false for going up (pop).
         * @param n_threads The maximum number of concurrent threads (subtrees) to traverse.
         * If the root has fewer children, all are traversed concurrently.
         * @param target_level The level at which doing parallelism is most optimal. When this parameter is 0, then we start spawning threads
         * @param init_func Optional Initialization function before traversing subtrees
         */
        void trie_traversal_impl_parallel(std::unique_ptr<Node> const& curr, 
            callback_func_t& callback_func, 
            std::size_t n_threads, 
            std::optional<initialization_func_t> init_func, 
            int target_level,
            std::vector<std::future<void>>& futures) {

            auto it = curr->children.cbegin();
            // If the target level is not achieved, blindly call the function recursively while traversing
            if (target_level != 0) {
                for (; it != curr->children.cend(); it++) {
                    callback_func(it->first, it->second->frequency, true, it->second->is_leaf());
                    // Decrease the target level by 1.
                    trie_traversal_impl_parallel(
                        it->second, 
                        callback_func, 
                        n_threads,
                        init_func,
                        target_level - 1,
                        futures
                    );
                    callback_func(it->first, it->second->frequency, false, it->second->is_leaf());
                }
            // The target level has been achieved, now spawn a thread for each node wherever possible.
            } else {
                for (; it != curr->children.cend(); it++) {
                    callback_func(it->first, it->second->frequency, true, it->second->is_leaf());
                    if (n_threads > futures.size()) {
                        futures.emplace_back(
                            std::async(
                                &Trie::trie_traversal_impl,
                                this,
                                std::cref(it->second), 
                                callback_func, 
                                init_func
                            )
                        );
                    } else {
                        // We don't have the luxury to multiprocess now. 
                        trie_traversal_impl(it->second, std::ref(callback_func), init_func);
                    }
                    callback_func(it->first, it->second->frequency, false, it->second->is_leaf());
                }
            }            
        }

        void merge_nodes(Node* dst, const Node* src) {
            for (const auto& [key, src_child] : src->children) {
                // If dst already has this child, update frequency and recurse.
                if (dst->has_child(key)) {
                    Node* dst_child = dst->children[key].get();
                    dst_child->frequency += src_child->frequency;
                    merge_nodes(dst_child, src_child.get());
                } else {
                    // Otherwise, deep copy this subtree.
                    dst->children[key] = clone_subtree(src_child.get());
                }
            }
        }

        // Deep clone a node and all its children.
        std::unique_ptr<Node> clone_subtree(const Node* node) {
            auto new_node = std::make_unique<Node>(node->is_sentinel);
            new_node->frequency = node->frequency;
            for (const auto& [key, child] : node->children) {
                new_node->children[key] = clone_subtree(child.get());
            }
            return new_node;
        }
};

#endif // FAST_SIMULATOR_TRIE_HDR