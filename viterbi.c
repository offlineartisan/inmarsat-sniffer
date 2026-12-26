/*
 * Viterbi decoder for rate 1/2, constraint length 7 convolutional code
 *
 * Polynomials: G1 = 109 (0b1101101), G2 = 79 (0b1001111)
 * Standard NASA/CCSDS code used in Inmarsat STD-C and Aero.
 *
 * This is a basic soft-decision Viterbi decoder with full traceback.
 * Not optimized -- correctness over speed.
 *
 * Copyright (c) 2026 CEMAXECUTER LLC
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include <limits.h>
#include <stdlib.h>
#include <string.h>

#include "viterbi.h"

#define G1 0x6D  /* 109 = 1101101 -- matches JAERO polys[0]=109 */
#define G2 0x4F  /* 79 = 1001111 -- matches JAERO polys[1]=79 */
#define K  7
#define RATE 2

/* Precomputed expected output symbols (g1 << 1) | g2 for even states (2*j, bit=0).
 * Because both G1 (0x6D) and G2 (0x4F) have bit 0 and bit 6 set, every butterfly
 * satisfies:
 *   encode_sym(2*j,     0) == sym_table[j]
 *   encode_sym(2*j,     1) == sym_table[j] ^ 3
 *   encode_sym(2*j + 1, 0) == sym_table[j] ^ 3
 *   encode_sym(2*j + 1, 1) == sym_table[j]
 */
static const uint8_t sym_table[VITERBI_STATES / 2] = {
    0, 1, 3, 2, 3, 2, 0, 1, 0, 1, 3, 2, 3, 2, 0, 1,
    2, 3, 1, 0, 1, 0, 2, 3, 2, 3, 1, 0, 1, 0, 2, 3
};

/* Compute expected output symbols for a given state transition.
 * state: current encoder state (6 bits for k=7)
 * input_bit: 0 or 1
 * Returns packed symbol pair: (g1 << 1) | g2 */
static inline int encode_sym(int state, int input_bit) {
    uint8_t sym = sym_table[state >> 1];
    return ((state ^ input_bit) & 1) ? (sym ^ 3) : sym;
}

void viterbi_init(viterbi_t *v, int num_bits) {
    v->num_bits = num_bits;
    v->traceback_len = num_bits + K;  /* extra for tail */

    /* Allocate path history: one 64-bit bitmask per time step (1 bit per state).
     * Bit s is 0 if predecessor 2*(s & 31) won, 1 if 2*(s & 31) + 1 won. */
    v->path_history = calloc((size_t)v->traceback_len, sizeof(uint64_t));

    /* Initialize path metrics -- state 0 is the starting state */
    for (int i = 0; i < VITERBI_STATES; i++)
        v->path_metric[i] = (i == 0) ? 0 : 0x7FFFFFFF;
}

uint32_t viterbi_decode(viterbi_t *v, const int8_t *soft_syms,
                         uint8_t *bits_out) {
    int T = v->num_bits;
    uint32_t *cur = v->path_metric;
    uint32_t *nxt = v->path_metric_new;

    /* Forward pass: 32 butterflies per step with precomputed 4-entry branch metrics */
    for (int t = 0; t < T; t++) {
        int s0 = (int)soft_syms[t * 2];      /* G1 */
        int s1 = (int)soft_syms[t * 2 + 1];  /* G2 */

        /* Exact Manhattan branch metrics to (-127, +127), handling s == -128 */
        uint32_t d0_0 = (uint32_t)abs(s0 + 127);
        uint32_t d0_1 = (uint32_t)(127 - s0);
        uint32_t d1_0 = (uint32_t)abs(s1 + 127);
        uint32_t d1_1 = (uint32_t)(127 - s1);

        uint32_t bm[4];
        bm[0] = d0_0 + d1_0;
        bm[1] = d0_0 + d1_1;
        bm[2] = d0_1 + d1_0;
        bm[3] = d0_1 + d1_1;

        uint32_t dec_lo = 0;
        uint32_t dec_hi = 0;

        for (int j = 0; j < VITERBI_STATES / 2; j++) {
            int s_a = j * 2;
            uint32_t pm_a = cur[s_a];
            uint32_t pm_b = cur[s_a + 1];

            uint8_t sym = sym_table[j];
            uint32_t m_same = bm[sym];
            uint32_t m_comp = bm[sym ^ 3];

            /* next_state = j (input bit 0): predecessors s_a (sym), s_b (sym ^ 3) */
            uint32_t cand_a0 = (pm_a < 0x7FFFFFFFu) ? (pm_a + m_same) : 0xFFFFFFFFu;
            uint32_t cand_b0 = (pm_b < 0x7FFFFFFFu) ? (pm_b + m_comp) : 0xFFFFFFFFu;
            uint32_t take_b0 = (uint32_t)(cand_b0 < cand_a0);
            nxt[j] = take_b0 ? cand_b0 : cand_a0;
            dec_lo |= take_b0 << j;

            /* next_state = j + 32 (input bit 1): predecessors s_a (sym ^ 3), s_b (sym) */
            uint32_t cand_a1 = (pm_a < 0x7FFFFFFFu) ? (pm_a + m_comp) : 0xFFFFFFFFu;
            uint32_t cand_b1 = (pm_b < 0x7FFFFFFFu) ? (pm_b + m_same) : 0xFFFFFFFFu;
            uint32_t take_b1 = (uint32_t)(cand_b1 < cand_a1);
            nxt[j + 32] = take_b1 ? cand_b1 : cand_a1;
            dec_hi |= take_b1 << j;
        }

        v->path_history[t] = (uint64_t)dec_lo | ((uint64_t)dec_hi << 32);

        uint32_t *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    if (cur != v->path_metric) {
        memcpy(v->path_metric, cur, VITERBI_STATES * sizeof(uint32_t));
    }

    /* Find best final state */
    uint32_t best_metric = 0xFFFFFFFF;
    int best_state = 0;
    for (int s = 0; s < VITERBI_STATES; s++) {
        if (v->path_metric[s] < best_metric) {
            best_metric = v->path_metric[s];
            best_state = s;
        }
    }

    /* Traceback directly into packed output bytes (MSB first) */
    if (T <= 0) return best_metric;
    memset(bits_out, 0, (size_t)((T + 7) / 8));
    int state = best_state;
    for (int t = T - 1; t >= 0; t--) {
        int bit = state >> 5;
        int dec = (int)((v->path_history[t] >> state) & 1ULL);
        if (bit)
            bits_out[t >> 3] |= (uint8_t)(0x80u >> (t & 7));
        state = ((state & 31) << 1) | dec;
    }

    return best_metric;
}

void viterbi_free(viterbi_t *v) {
    free(v->path_history);
    v->path_history = NULL;
}

void viterbi_encode(const uint8_t *bits, int num_bits, uint8_t *syms_out) {
    int state = 0;
    for (int i = 0; i < num_bits; i++) {
        int bit = (bits[i / 8] >> (7 - i % 8)) & 1;
        int sym = encode_sym(state, bit);
        syms_out[i * 2]     = (sym >> 1) & 1;
        syms_out[i * 2 + 1] = sym & 1;
        state = (state >> 1) | (bit << (K - 2));
    }
}

float viterbi_ber(const uint8_t *bits, int num_bits, const int8_t *soft_syms) {
    if (num_bits <= 0) return 0.5f;
    uint8_t *syms = malloc((size_t)num_bits * 2);
    if (!syms) return 0.5f;
    viterbi_encode(bits, num_bits, syms);
    int errors = 0;
    for (int i = 0; i < num_bits * 2; i++)
        if ((soft_syms[i] > 0) != syms[i])
            errors++;
    free(syms);
    return (float)errors / (num_bits * 2);
}
