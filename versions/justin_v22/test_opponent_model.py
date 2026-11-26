"""Tests for opponent_model.py (task 4.9). Run: cd bots/safe_v5 && python3 -m unittest test_opponent_model"""
import math
import os
import random
import re
import unittest

import chess

import opponent_model as om
from referee import FowBoard


def feats(fen, uci):
    board = FowBoard(fen)
    vec = om.features(board, chess.Move.from_uci(uci))
    return dict(zip(om.FEATURES, vec))


def random_positions(count, seed, max_plies=80):
    """Positions from random pseudo-legal play (no position where the mover can capture a king)."""
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        board = FowBoard()
        for _ in range(rng.randrange(1, max_plies)):
            moves = list(board.generate_pseudo_legal_moves())
            if not moves:
                break
            board.push(rng.choice(moves))
            enemy_king = board.king(not board.turn)
            if enemy_king is None or board.is_attacked_by(board.turn, enemy_king):
                board.pop()
                break
        out.append(board.copy(stack=False))
    return out


class KingAttackTest(unittest.TestCase):
    def test_rook_check_open_and_blocked(self):
        fen = '4k3/8/8/8/8/8/8/R6K w - - 0 1'
        self.assertEqual(feats(fen, 'a1e1')['check_direct'], 1)
        self.assertEqual(feats(fen, 'a1a8')['check_direct'], 1)
        self.assertEqual(feats(fen, 'a1d1')['check_direct'], 0)
        blocked = '4k3/8/8/4p3/8/8/8/R6K w - - 0 1'
        self.assertEqual(feats(blocked, 'a1e1')['check_direct'], 0)
        self.assertEqual(feats(blocked, 'a1a8')['check_direct'], 1)

    def test_bishop_check_open_and_blocked(self):
        fen = '4k3/8/8/8/8/8/8/3B3K w - - 0 1'
        self.assertEqual(feats(fen, 'd1a4')['check_direct'], 1)
        self.assertEqual(feats(fen, 'd1h5')['check_direct'], 1)
        self.assertEqual(feats(fen, 'd1e2')['check_direct'], 0)
        blocked = '4k3/3p4/8/8/8/8/8/3B3K w - - 0 1'
        self.assertEqual(feats(blocked, 'd1a4')['check_direct'], 0)
        self.assertEqual(feats(blocked, 'd1h5')['check_direct'], 1)

    def test_discovered_attack(self):
        # Queen h1 behind the knight h4, our king h8: every knight move uncovers the h-file.
        fen = '7k/8/8/8/7N/8/8/K6Q w - - 0 1'
        for uci in ('h4g6', 'h4f5', 'h4f3', 'h4g2'):
            self.assertEqual(feats(fen, uci)['check_disc'], 1, uci)
        self.assertEqual(feats(fen, 'h4g6')['check_direct'], 1)   # the knight on g6 also attacks h8
        self.assertEqual(feats(fen, 'h4f5')['check_direct'], 0)
        self.assertEqual(feats(fen, 'h1g1')['check_disc'], 0)     # the queen itself moving
        # A pawn moving along the line keeps blocking; capturing off the line uncovers it.
        fen = '4k3/8/8/8/3p4/4P3/8/K3R3 w - - 0 1'
        self.assertEqual(feats(fen, 'e3e4')['check_disc'], 0)
        f = feats(fen, 'e3d4')
        self.assertEqual((f['check_disc'], f['cap_P']), (1, 1))

    def test_en_passant_discovered_attack_along_the_rank(self):
        f = feats('8/8/8/k2pP2R/8/8/8/4K3 w - d6 0 1', 'e5d6')
        self.assertEqual((f['cap_P'], f['check_disc'], f['check_direct']), (1, 1, 0))

    def test_castling_rook_check(self):
        fen = '5k2/8/8/8/8/8/8/R3K2R w KQ - 0 1'
        f = feats(fen, 'e1g1')
        self.assertEqual((f['castle'], f['pc_K'], f['check_direct'], f['check_disc']), (1, 1, 1, 0))
        f = feats(fen, 'e1c1')
        self.assertEqual((f['castle'], f['check_direct']), (1, 0))

    def test_promotion(self):
        fen = 'r6k/1P6/8/8/8/8/8/1K6 w - - 0 1'
        f = feats(fen, 'b7b8q')
        self.assertEqual((f['promo_Q'], f['promo_under'], f['push'], f['check_direct']), (1, 0, 0, 1))
        f = feats(fen, 'b7b8n')
        self.assertEqual((f['promo_Q'], f['promo_under'], f['check_direct']), (0, 1, 0))
        f = feats(fen, 'b7a8q')
        self.assertEqual((f['cap_R'], f['promo_Q'], f['check_direct']), (1, 1, 1))
        f = feats(fen, 'b7a8r')
        self.assertEqual((f['cap_R'], f['promo_under'], f['check_direct']), (1, 1, 1))

    def test_check_interactions(self):
        fen = 'r6k/1P6/8/8/8/8/8/1K6 w - - 0 1'
        f = feats(fen, 'b7a8q')
        self.assertEqual((f['check_capture'], f['check_Q'], f['check_R']), (1, 1, 0))
        f = feats(fen, 'b7b8q')
        self.assertEqual((f['check_capture'], f['check_Q']), (0, 1))
        f = feats(fen, 'b7a8r')
        self.assertEqual((f['check_capture'], f['check_R'], f['check_Q']), (1, 1, 0))
        f = feats('7k/8/8/8/7N/8/8/K6Q w - - 0 1', 'h4g6')  # knight check plus discovered queen
        self.assertEqual((f['check_direct'], f['check_disc'], f['check_Q'], f['check_capture']), (1, 1, 0, 0))
        f = feats('7k/8/8/8/7N/8/8/K6Q w - - 0 1', 'h4f5')  # discovered only: not a queen check
        self.assertEqual((f['check_Q'], f['check_disc']), (0, 1))
        f = feats('4k3/8/8/8/8/8/8/R6K w - - 0 1', 'a1e1')
        self.assertEqual((f['check_R'], f['check_Q']), (1, 0))
        f = feats('5k2/8/8/8/8/8/8/R3K2R w KQ - 0 1', 'e1g1')  # castling check counts as direct only
        self.assertEqual((f['check_direct'], f['check_R']), (1, 0))

    def test_king_zone(self):
        f = feats('4k3/8/8/8/4N3/8/8/K7 w - - 0 1', 'e4d6')  # d6 knight hits e8 and f7
        self.assertEqual((f['king_zone'], f['check_direct']), (2, 1))


class OwnKingTest(unittest.TestCase):
    def test_king_walks_into_attack(self):
        fen = '4k3/8/8/8/8/8/3r4/4K3 w - - 0 1'
        self.assertEqual(feats(fen, 'e1d1')['suicide'], 1)
        self.assertEqual(feats(fen, 'e1e2')['suicide'], 1)
        self.assertEqual(feats(fen, 'e1f1')['suicide'], 0)
        f = feats(fen, 'e1d2')
        self.assertEqual((f['suicide'], f['cap_R'], f['suicide_check']), (0, 1, 0))

    def test_in_check_xray_through_the_old_king_square(self):
        fen = '4k3/8/8/8/8/8/8/r3K3 w - - 0 1'
        f = feats(fen, 'e1f1')  # still on the rook's rank: attacked through e1
        self.assertEqual((f['suicide'], f['suicide_check']), (1, 1))
        f = feats(fen, 'e1e2')
        self.assertEqual((f['suicide'], f['suicide_check']), (0, 0))

    def test_pinned_piece(self):
        f = feats('4k3/4r3/8/8/8/8/4N3/4K3 w - - 0 1', 'e2c3')
        self.assertEqual((f['suicide'], f['suicide_check']), (1, 0))

    def test_castling_into_attack(self):
        self.assertEqual(feats('5k2/8/8/8/8/8/6r1/4K2R w K - 0 1', 'e1g1')['suicide'], 1)


class ExchangeAndShapeTest(unittest.TestCase):
    def test_captures(self):
        f = feats('4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1', 'e4d5')
        self.assertEqual([f[n] for n in ('cap_P', 'cap_N', 'cap_B', 'cap_R', 'cap_Q')], [0, 0, 0, 0, 1])
        self.assertEqual(f['see_loss'], 0)
        f = feats('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1', 'e5d6')  # en passant counts as a pawn
        self.assertEqual(f['cap_P'], 1)
        f = feats('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1', 'e5e6')
        self.assertEqual((f['cap_P'], f['push']), (0, 1))

    def test_hanging_and_defended_destination(self):
        f = feats('4k3/8/3p4/8/8/Q7/8/4K3 w - - 0 1', 'a3c5')  # pawn d6 takes, nobody recaptures
        self.assertEqual((f['hang'], f['see_loss']), (9, 9))
        f = feats('4k3/8/3p4/8/1P6/2Q5/8/4K3 w - - 0 1', 'c3c5')  # b4 recaptures: lose 9 - 1
        self.assertEqual((f['hang'], f['see_loss']), (0, 8))
        f = feats('4k3/8/3p4/8/8/Q7/8/4K3 w - - 0 1', 'a3a5')
        self.assertEqual((f['hang'], f['see_loss']), (0, 0))

    def test_escape_and_origin_loss(self):
        fen = '4k3/8/3p4/4N3/8/8/8/4K3 w - - 0 1'  # knight e5 attacked by pawn d6
        f = feats(fen, 'e5f3')
        self.assertEqual((f['escape'], f['from_loss'], f['hang']), (3, 3, 0))
        f = feats(fen, 'e5f7')  # into our king's reach
        self.assertEqual((f['escape'], f['from_loss'], f['hang'], f['see_loss']), (0, 3, 3, 3))
        f = feats('4k3/8/3p4/4N3/3P4/8/8/4K3 w - - 0 1', 'e5f3')  # pawn d4 defends e5: lose 3 - 1
        self.assertEqual((f['escape'], f['from_loss']), (3, 2))

    def test_threat(self):
        fen = '4k3/8/8/8/4q3/8/8/KN6 w - - 0 1'
        self.assertEqual(feats(fen, 'b1c3')['threat'], 9)
        self.assertEqual(feats(fen, 'b1d2')['threat'], 9)
        self.assertEqual(feats(fen, 'b1a3')['threat'], 0)
        self.assertEqual(feats('4k3/8/8/3p4/8/8/8/KN6 w - - 0 1', 'b1c3')['threat'], 1)

    def test_slider_attacks_use_post_move_occupancy(self):
        # Bishop d4 -> f6: from f6 it still hits the rook b2 through its own old square d4.
        f = feats('8/7k/8/8/3B4/8/1r6/K7 w - - 0 1', 'd4f6')
        self.assertEqual(f['threat'], 5)

    def test_castling_uses_the_rook_on_its_new_square(self):
        # In check from the rook a1; after O-O the rook on f1 shields the king on g1.
        f = feats('5k2/8/8/8/8/8/8/r3K2R w K - 0 1', 'e1g1')
        self.assertEqual((f['castle'], f['suicide'], f['suicide_check']), (1, 0, 0))

    def test_opening_shape_and_distances(self):
        start = chess.STARTING_FEN
        f = feats(start, 'g1f3')
        self.assertEqual((f['pc_N'], f['dist_king'], f['approach'], f['q_approach']), (1, 5, 2, 0))
        self.assertEqual((f['center_gain'], f['develop'], f['forward'], f['mobility_gain']), (2, 1, 2, 3))
        f = feats(start, 'e2e4')
        self.assertEqual((f['double_push'], f['push'], f['pawn_center'], f['dist_king']), (1, 0, 2, 4))
        f = feats(start, 'e2e3')
        self.assertEqual((f['push'], f['double_push'], f['pawn_center']), (1, 0, 1))
        f = feats('4k3/8/8/8/8/8/8/3QK3 w - - 0 1', 'd1d7')
        self.assertEqual((f['pc_Q'], f['approach'], f['q_approach'], f['dist_king']), (1, 6, 6, 1))
        f = feats('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1', 'b8c6')  # black mover
        self.assertEqual((f['develop'], f['forward'], f['center_gain']), (1, 2, 2))


class ModelTest(unittest.TestCase):
    def setUp(self):
        rng = random.Random(7)
        self.weights = {name: rng.uniform(-2, 2) for name in om.FEATURES}
        self.positions = random_positions(150, seed=11)

    def test_logits_match_features_and_move_order(self):
        # Random-play positions plus every hand-made position of this file (castling, en passant,
        # promotions, pins, checks), with several random weight vectors.
        with open(os.path.abspath(__file__)) as handle:
            fens = sorted(set(re.findall(r"'([1-8pnbrqkPNBRQK/]+ [wb] [-KQkq]+ [-a-h1-8]+ \d+ \d+)'", handle.read())))
        self.assertGreater(len(fens), 20)
        hand = [FowBoard(fen) for fen in fens] + [FowBoard()]
        for seed in (1, 2, 3):
            rng = random.Random(seed)
            weights = {name: rng.uniform(-3, 3) for name in om.FEATURES}
            wvec = om.weight_vector(weights)
            for board in hand:
                for (move, logit), (move2, vec) in zip(om.move_logits(board, weights), om.feature_rows(board)):
                    self.assertEqual(move, move2)
                    self.assertAlmostEqual(logit, sum(w * v for w, v in zip(wvec, vec)), places=9)
        wvec = om.weight_vector(self.weights)
        checked = 0
        for board in self.positions:
            logits = om.move_logits(board, self.weights)
            self.assertEqual([m for m, _ in logits], list(board.generate_pseudo_legal_moves()))
            for move, logit in logits:
                vec = om.features(board, move)
                self.assertEqual(len(vec), len(om.FEATURES))
                self.assertAlmostEqual(logit, sum(w * v for w, v in zip(wvec, vec)), places=9)
                checked += 1
        self.assertGreater(checked, 2000)

    def test_probabilities_sum_to_one(self):
        for eps in (0.0, 0.02, 0.5, 1.0):
            for board in self.positions[:40]:
                probs = om.move_probabilities(board, self.weights, eps)
                self.assertAlmostEqual(sum(p for _, p in probs), 1.0, places=12)
                self.assertTrue(all(p > 0 for _, p in probs) or eps == 0)
        probs = om.move_probabilities(FowBoard())  # default weights
        self.assertAlmostEqual(sum(p for _, p in probs), 1.0, places=12)
        self.assertEqual(len(probs), 20)

    def test_eps_mixing(self):
        for board in self.positions[:30]:
            p0 = om.move_probabilities(board, self.weights, 0.0)
            pe = om.move_probabilities(board, self.weights, 0.1)
            n = len(p0)
            for (m0, a), (m1, b) in zip(p0, pe):
                self.assertEqual(m0, m1)
                self.assertAlmostEqual(b, 0.9 * a + 0.1 / n, places=12)
            uniform = om.move_probabilities(board, self.weights, 1.0)
            self.assertTrue(all(abs(p - 1.0 / n) < 1e-12 for _, p in uniform))
            zero = om.move_probabilities(board, {}, 0.3)
            self.assertTrue(all(abs(p - 1.0 / n) < 1e-12 for _, p in zero))

    def test_stable_softmax_with_large_logits(self):
        big = {name: 1e6 * w for name, w in self.weights.items()}
        for board in self.positions[:30]:
            probs = om.move_probabilities(board, big, 0.02)
            self.assertTrue(all(math.isfinite(p) for _, p in probs))
            self.assertAlmostEqual(sum(p for _, p in probs), 1.0, places=9)
        self.assertEqual(om.softmax_mix([1000.0, 0.0, -1000.0], 0.0)[0], 1.0)
        self.assertEqual(om.softmax_mix([], 0.1), [])

    def test_make_move_model_matches_move_probabilities(self):
        model = om.make_move_model(self.weights, 0.05)
        for board in self.positions[:20]:
            self.assertEqual(model(board), om.move_probabilities(board, self.weights, 0.05))

    def test_weights_changed_in_place_are_used(self):
        board = FowBoard()
        weights = dict(self.weights)
        first = om.move_logits(board, weights)
        weights['cap_Q'] += 1.0
        weights['develop'] += 1.0   # changes the logits of knight moves from the start position
        second = om.move_logits(board, weights)
        self.assertNotEqual([z for _, z in first], [z for _, z in second])
        self.assertEqual(second, om.move_logits(board, dict(weights)))
        weights['cap_Q'] = float('nan')
        with self.assertRaises(ValueError):
            om.move_probabilities(board, weights, 0.02)
        with self.assertRaises(ValueError):
            om.move_probabilities(board, self.weights, float('nan'))

    def test_bad_weights_are_rejected(self):
        with self.assertRaises(ValueError):
            om.check_weights({'no_such_feature': 1.0})
        with self.assertRaises(ValueError):
            om.check_weights({'cap_Q': float('nan')})
        with self.assertRaises(ValueError):
            om.check_weights({}, eps=1.5)
        with self.assertRaises(ValueError):
            om.make_move_model({'cap_Q': float('inf')})

    def test_default_weights(self):
        self.assertEqual(set(om.DEFAULT_WEIGHTS), set(om.FEATURES))
        self.assertTrue(0.0 <= om.DEFAULT_EPS <= 1.0)
        import opponent_weights_v4 as v4
        self.assertEqual(set(v4.WEIGHTS), set(om.FEATURES))
        om.check_weights(v4.WEIGHTS, v4.EPS)
        # Fitted signs that the belief relies on: captures and king attacks are preferred,
        # moves that leave the own king capturable are avoided.
        for name in ('cap_Q', 'cap_R', 'check_direct', 'check_disc'):
            self.assertGreater(om.DEFAULT_WEIGHTS[name], 0, name)
        self.assertLess(om.DEFAULT_WEIGHTS['suicide'], 0)

    def test_board_is_not_changed(self):
        for board in self.positions[:20]:
            before = (board.fen(), board.ep_square, board.castling_rights)
            om.move_probabilities(board, self.weights, 0.02)
            self.assertEqual(before, (board.fen(), board.ep_square, board.castling_rights))

    def test_king_capture_has_no_capture_feature(self):
        # Never happens in a real position (the game would be over), but must not crash.
        f = feats('4k3/8/8/8/8/8/8/4R2K w - - 0 1', 'e1e8')
        self.assertEqual([f[n] for n in ('cap_P', 'cap_N', 'cap_B', 'cap_R', 'cap_Q')], [0] * 5)

    def test_missing_king_does_not_crash(self):
        board = FowBoard('8/8/8/8/8/8/4P3/4K3 w - - 0 1')  # our (black) king is missing
        probs = om.move_probabilities(board, self.weights, 0.02)
        self.assertAlmostEqual(sum(p for _, p in probs), 1.0, places=12)

    def test_no_numpy(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'opponent_model.py')
        with open(path) as handle:
            source = handle.read()
        self.assertIsNone(re.search(r'^\s*(import|from)\s+numpy', source, re.MULTILINE))


# safe_v22 (task 4.32): the passed-pawn terms (pp_leaf, pp_qpromo, pos_passed) are off for these
# inherited tests; test_v22.py tests them. Wraps any setUpModule / tearDownModule defined above.
from unittest.mock import patch as _v22_patch  # noqa: E402
import bot as _v22_bot  # noqa: E402
_V22_OFF = _v22_patch.dict(_v22_bot.WEIGHTS, pp_leaf=0, pp_qpromo=0, pos_passed=0.0)
_v22_setup = globals().get('setUpModule')
_v22_teardown = globals().get('tearDownModule')


def setUpModule():  # noqa: F811
    if _v22_setup is not None:
        _v22_setup()
    _V22_OFF.start()


def tearDownModule():  # noqa: F811
    _V22_OFF.stop()
    if _v22_teardown is not None:
        _v22_teardown()


if __name__ == '__main__':
    unittest.main()
