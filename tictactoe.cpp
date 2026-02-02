#include <array>
#include <cassert>
#include <cctype>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

class Board {
public:
    static constexpr int N = 3;
    static constexpr int CELLS = N * N;

    Board() { cells.fill(' '); }

    bool is_valid_move(int idx) const {
        return idx >= 0 && idx < CELLS && cells[idx] == ' ';
    }

    bool make_move(int idx, char player) {
        if (!is_valid_move(idx)) return false;
        cells[idx] = player;
        return true;
    }

    void undo_move(int idx) {
        if (idx >= 0 && idx < CELLS) cells[idx] = ' ';
    }

    bool is_full() const {
        for (char c : cells) if (c == ' ') return false;
        return true;
    }

    std::vector<int> legal_moves() const {
        std::vector<int> moves;
        moves.reserve(CELLS);
        for (int i = 0; i < CELLS; i++) {
            if (cells[i] == ' ') moves.push_back(i);
        }
        return moves;
    }

    std::optional<char> winner() const {
        // Rows
        for (int r = 0; r < N; r++) {
            int i = r * N;
            if (cells[i] != ' ' && cells[i] == cells[i + 1] && cells[i] == cells[i + 2])
                return cells[i];
        }
        // Cols
        for (int c = 0; c < N; c++) {
            if (cells[c] != ' ' && cells[c] == cells[c + N] && cells[c] == cells[c + 2 * N])
                return cells[c];
        }
        // Diagonals
        if (cells[0] != ' ' && cells[0] == cells[4] && cells[0] == cells[8]) return cells[0];
        if (cells[2] != ' ' && cells[2] == cells[4] && cells[2] == cells[6]) return cells[2];

        return std::nullopt;
    }

    bool terminal() const {
        return winner().has_value() || is_full();
    }

    // Simple heuristic: for Tic-Tac-Toe minimax can solve perfectly without much eval,
    // but we keep an evaluation function for "resume language" and clarity.
    // Score from perspective of maxPlayer: win=+10, loss=-10, draw=0.
    int evaluate(char maxPlayer) const {
        auto w = winner();
        if (!w.has_value()) return 0;
        if (w.value() == maxPlayer) return 10;
        return -10;
    }

    void print() const {
        auto cell = [&](int idx) -> char {
            return cells[idx] == ' ' ? '.' : cells[idx];
        };

        std::cout << "\n";
        for (int r = 0; r < N; r++) {
            std::cout << "  ";
            for (int c = 0; c < N; c++) {
                std::cout << cell(r * N + c);
                if (c < N - 1) std::cout << " | ";
            }
            std::cout << "\n";
            if (r < N - 1) std::cout << " ---+---+---\n";
        }
        std::cout << "\n";
        std::cout << "Index map:\n";
        std::cout << "  0 | 1 | 2\n";
        std::cout << " ---+---+---\n";
        std::cout << "  3 | 4 | 5\n";
        std::cout << " ---+---+---\n";
        std::cout << "  6 | 7 | 8\n\n";
    }

private:
    std::array<char, CELLS> cells;
};

class Engine {
public:
    struct Result {
        int bestMove = -1;
        int score = 0;
        int nodes = 0;
    };

    Result best_move(Board& board, char aiPlayer) {
        nodesVisited = 0;
        char humanPlayer = other(aiPlayer);

        // If board is already terminal, no move.
        if (board.terminal()) return {-1, board.evaluate(aiPlayer), nodesVisited};

        int bestScore = std::numeric_limits<int>::min();
        int bestMove = -1;

        // Move ordering helps alpha-beta pruning a bit.
        // Center, corners, edges.
        for (int m : ordered_moves(board)) {
            board.make_move(m, aiPlayer);
            int score = minimax(board, /*depth=*/0, /*isMax=*/false,
                                aiPlayer, humanPlayer,
                                std::numeric_limits<int>::min(),
                                std::numeric_limits<int>::max());
            board.undo_move(m);

            if (score > bestScore) {
                bestScore = score;
                bestMove = m;
            }
        }

        return {bestMove, bestScore, nodesVisited};
    }

private:
    int nodesVisited = 0;

    static char other(char p) { return (p == 'X') ? 'O' : 'X'; }

    // Prefer center, corners, then edges for better pruning / quicker wins.
    std::vector<int> ordered_moves(const Board& board) const {
        static const int order[] = {4, 0, 2, 6, 8, 1, 3, 5, 7};
        std::vector<int> moves;
        moves.reserve(9);
        for (int idx : order) {
            if (board.is_valid_move(idx)) moves.push_back(idx);
        }
        return moves;
    }

    int minimax(Board& board, int depth, bool isMax,
                char maxPlayer, char minPlayer,
                int alpha, int beta) {
        nodesVisited++;

        if (board.terminal()) {
            // Depth tie-break: prefer faster wins, slower losses.
            int base = board.evaluate(maxPlayer);
            if (base == 10) return base - depth;
            if (base == -10) return base + depth;
            return 0;
        }

        if (isMax) {
            int best = std::numeric_limits<int>::min();
            for (int m : ordered_moves(board)) {
                board.make_move(m, maxPlayer);
                int val = minimax(board, depth + 1, false, maxPlayer, minPlayer, alpha, beta);
                board.undo_move(m);

                best = std::max(best, val);
                alpha = std::max(alpha, best);
                if (beta <= alpha) break; // alpha-beta pruning
            }
            return best;
        } else {
            int best = std::numeric_limits<int>::max();
            for (int m : ordered_moves(board)) {
                board.make_move(m, minPlayer);
                int val = minimax(board, depth + 1, true, maxPlayer, minPlayer, alpha, beta);
                board.undo_move(m);

                best = std::min(best, val);
                beta = std::min(beta, best);
                if (beta <= alpha) break; // alpha-beta pruning
            }
            return best;
        }
    }
};

// ------------------ Unit Tests ------------------

static void run_tests() {
    {
        Board b;
        assert(!b.winner().has_value());
        assert(!b.is_full());
        assert(b.is_valid_move(0));
        assert(!b.is_valid_move(99));
    }
    {
        Board b;
        // Row win for X: 0,1,2
        b.make_move(0, 'X');
        b.make_move(1, 'X');
        b.make_move(2, 'X');
        assert(b.winner().has_value());
        assert(b.winner().value() == 'X');
        assert(b.terminal());
        assert(b.evaluate('X') == 10);
        assert(b.evaluate('O') == -10);
    }
    {
        Board b;
        // Col win for O: 0,3,6
        b.make_move(0, 'O');
        b.make_move(3, 'O');
        b.make_move(6, 'O');
        assert(b.winner().has_value());
        assert(b.winner().value() == 'O');
    }
    {
        Board b;
        // Diagonal win: 0,4,8
        b.make_move(0, 'X');
        b.make_move(4, 'X');
        b.make_move(8, 'X');
        assert(b.winner().has_value());
        assert(b.winner().value() == 'X');
    }
    {
        // Engine should find immediate winning move
        Board b;
        Engine e;
        // X to play: X X .
        //           O O .
        //           . . .
        b.make_move(0, 'X');
        b.make_move(1, 'X');
        b.make_move(3, 'O');
        b.make_move(4, 'O');

        auto r = e.best_move(b, 'X');
        assert(r.bestMove == 2); // win now
    }
    {
        // Engine should block opponent immediate win
        Board b;
        Engine e;
        // O threatens: O O .
        // X . .
        // . X .
        // X to play must block at 2
        b.make_move(0, 'O');
        b.make_move(1, 'O');
        b.make_move(3, 'X');
        b.make_move(7, 'X');

        auto r = e.best_move(b, 'X');
        assert(r.bestMove == 2);
    }

    std::cout << "[OK] All unit tests passed.\n";
}

// ------------------ CLI Game ------------------

static std::optional<int> parse_int(const std::string& s) {
    if (s.empty()) return std::nullopt;
    for (char ch : s) if (!std::isdigit(static_cast<unsigned char>(ch))) return std::nullopt;
    try {
        int v = std::stoi(s);
        return v;
    } catch (...) {
        return std::nullopt;
    }
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--test") {
        run_tests();
        return 0;
    }

    Board board;
    Engine engine;

    char human = 'X';
    char ai = 'O';

    std::cout << "Tic-Tac-Toe (You vs Engine)\n";
    std::cout << "Choose your side (X goes first). Enter X or O: ";
    std::string side;
    std::getline(std::cin, side);
    if (!side.empty()) {
        char c = static_cast<char>(std::toupper(static_cast<unsigned char>(side[0])));
        if (c == 'O') { human = 'O'; ai = 'X'; }
    }

    char turn = 'X';

    while (!board.terminal()) {
        board.print();

        if (turn == human) {
            std::cout << "Your move (" << human << "). Enter cell index 0-8: ";
            std::string input;
            std::getline(std::cin, input);
            auto mv = parse_int(input);
            if (!mv.has_value() || !board.make_move(mv.value(), human)) {
                std::cout << "Invalid move. Try again.\n";
                continue;
            }
        } else {
            auto r = engine.best_move(board, ai);
            std::cout << "Engine (" << ai << ") plays: " << r.bestMove
                      << "  [score=" << r.score << ", nodes=" << r.nodes << "]\n";
            board.make_move(r.bestMove, ai);
        }

        turn = (turn == 'X') ? 'O' : 'X';
    }

    board.print();
    auto w = board.winner();
    if (w.has_value()) {
        std::cout << "Winner: " << w.value() << "\n";
    } else {
        std::cout << "Draw.\n";
    }

    return 0;
}
