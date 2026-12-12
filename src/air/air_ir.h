/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef AIR_IR_H
#define AIR_IR_H

/*
 * A small form of our own for an LLVM module, as much of it as a Metal
 * function needs, and what writes it as bitcode with no LLVM.
 *
 * It holds types, constants, globals, functions with their arguments and
 * basic blocks, instructions, calls of declared functions, and metadata with
 * named lists of it. It was read off the calls of LLVM's C interface that
 * nir_to_air.c made, and the builder below has one function for each of
 * them, named after it, so that a translator written for LLVM's builder goes
 * over line by line.
 *
 * Unlike LLVM's builder, this one folds nothing: an add of two constants is
 * an instruction. A translator that wants a constant makes one.
 *
 * Everything belongs to its module and is freed with it (ralloc). Types are
 * made once: two calls for the same type give the same pointer. Constants
 * are not: the writer finds equal ones itself.
 *
 * Pointers are opaque, as in LLVM 15 and later: a pointer type has an address
 * space and nothing else. Loads, stores, GEPs and calls name the type they
 * work on.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "util/list.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Types.
 */

enum air_type_kind {
   AIR_TYPE_VOID,
   AIR_TYPE_HALF,
   AIR_TYPE_FLOAT,
   AIR_TYPE_DOUBLE,
   AIR_TYPE_INT,
   AIR_TYPE_POINTER,
   AIR_TYPE_VECTOR,
   AIR_TYPE_ARRAY,
   /* A literal struct, which has no name. */
   AIR_TYPE_STRUCT,
   /* A struct with a name and no body, as the public compiler's
    * %struct._texture_2d_t. */
   AIR_TYPE_OPAQUE_STRUCT,
   AIR_TYPE_FUNCTION,
   /* Of a basic block and of metadata: the writer's, never a value's. */
   AIR_TYPE_LABEL,
   AIR_TYPE_METADATA,
};

struct air_type {
   enum air_type_kind kind;
   /* INT: the width in bits. POINTER: the address space. VECTOR and ARRAY:
    * the number of elements. STRUCT and FUNCTION: the number of members or
    * of parameters. */
   uint32_t n;
   /* VECTOR and ARRAY: the element. FUNCTION: what it returns. POINTER: what
    * it points at, NULL for an opaque pointer. */
   struct air_type *element;
   /* OPAQUE_STRUCT: its name. */
   const char *name;
   /* STRUCT: the members. FUNCTION: the parameters. */
   struct air_type **members;
   /* STRUCT: packed. FUNCTION: takes more arguments than it names. */
   bool packed;
   bool vararg;

   /* The writer's number for it. */
   uint32_t index;
   struct list_head link;
};

struct air_module;

struct air_type *air_type_void(struct air_module *m);
struct air_type *air_type_half(struct air_module *m);
struct air_type *air_type_float(struct air_module *m);
struct air_type *air_type_double(struct air_module *m);
struct air_type *air_type_int(struct air_module *m, unsigned bits);
struct air_type *air_type_pointer(struct air_module *m, unsigned address_space);
/* A pointer with the type it points at, as LLVM had them before opaque
 * pointers. Metal's compiler finds a texture or a sampler that is read
 * from memory only through such a pointer to its named struct. */
struct air_type *air_type_typed_pointer(struct air_module *m,
                                        struct air_type *pointee,
                                        unsigned address_space);
struct air_type *air_type_opaque_struct(struct air_module *m, const char *name);

/* Makes a module of opaque pointers one of typed pointers: each opaque
 * pointer a pointer to i8, with a bitcast wherever a use wants another
 * pointee (air_typed.c). Textures and samplers the caller types itself. A
 * function of the dialect that is declared with an opaque pointer is
 * refused: the dialect's functions want their own types. Ends with
 * air_module_check_typed. */
bool air_module_type_pointers(struct air_module *m, char **error);
/* Whether a module of typed pointers is whole: no opaque pointer anywhere,
 * and every load, store, GEP, alloca, call, select and phi of the types its
 * pointers point at. */
bool air_module_check_typed(const struct air_module *m, char **error);
bool air_module_has_typed_pointers(const struct air_module *m);
struct air_type *air_type_vector(struct air_module *m, struct air_type *element,
                                 unsigned count);
struct air_type *air_type_array(struct air_module *m, struct air_type *element,
                                unsigned count);
struct air_type *air_type_struct(struct air_module *m,
                                 struct air_type *const *members,
                                 unsigned count, bool packed);
struct air_type *air_type_function(struct air_module *m, struct air_type *returns,
                                   struct air_type *const *params,
                                   unsigned count, bool vararg);

/* A vector's or an array's element, and a scalar itself. */
static inline struct air_type *
air_type_scalar(struct air_type *type)
{
   return type->kind == AIR_TYPE_VECTOR ? type->element : type;
}

/* A vector's elements, and 1 for anything else. */
static inline unsigned
air_type_components(const struct air_type *type)
{
   return type->kind == AIR_TYPE_VECTOR ? type->n : 1;
}

static inline bool
air_type_is_float(const struct air_type *type)
{
   return type->kind == AIR_TYPE_HALF || type->kind == AIR_TYPE_FLOAT ||
          type->kind == AIR_TYPE_DOUBLE;
}

/* The width of a scalar's or a vector's element: 16, 32, 64, an integer's. */
unsigned air_type_bit_size(const struct air_type *type);

/*
 * Values.
 */

enum air_value_kind {
   /* Constants. */
   AIR_VALUE_CONST_INT,
   AIR_VALUE_CONST_FLOAT,
   /* zeroinitializer, or a null pointer. A scalar integer's or float's
    * null is a CONST_INT or CONST_FLOAT of 0, as LLVM has it. */
   AIR_VALUE_CONST_NULL,
   AIR_VALUE_CONST_UNDEF,
   AIR_VALUE_CONST_POISON,
   /* A vector of constants, each element on its own. The writer writes one
    * of integers or floats as a DATA record, element by element. */
   AIR_VALUE_CONST_VECTOR,
   /* A struct or an array of constants. */
   AIR_VALUE_CONST_AGGREGATE,
   /* A cast of a constant, as a constant expression: op and one operand. */
   AIR_VALUE_CONST_CAST,

   /* Globals. The value's type is a pointer. */
   AIR_VALUE_FUNCTION,
   AIR_VALUE_GLOBAL,

   AIR_VALUE_ARGUMENT,
   AIR_VALUE_INSTR,
};

/* Instructions. The names are LLVM's. */
enum air_op {
   /* Two operands. */
   AIR_OP_ADD,
   AIR_OP_SUB,
   AIR_OP_MUL,
   AIR_OP_UDIV,
   AIR_OP_SDIV,
   AIR_OP_UREM,
   AIR_OP_SREM,
   AIR_OP_SHL,
   AIR_OP_LSHR,
   AIR_OP_ASHR,
   AIR_OP_AND,
   AIR_OP_OR,
   AIR_OP_XOR,
   AIR_OP_FADD,
   AIR_OP_FSUB,
   AIR_OP_FMUL,
   AIR_OP_FDIV,
   AIR_OP_FREM,

   /* One operand. */
   AIR_OP_FNEG,

   /* Casts: one operand, to the value's type. */
   AIR_OP_TRUNC,
   AIR_OP_ZEXT,
   AIR_OP_SEXT,
   AIR_OP_FPTOUI,
   AIR_OP_FPTOSI,
   AIR_OP_UITOFP,
   AIR_OP_SITOFP,
   AIR_OP_FPTRUNC,
   AIR_OP_FPEXT,
   AIR_OP_PTRTOINT,
   AIR_OP_INTTOPTR,
   AIR_OP_BITCAST,
   AIR_OP_ADDRSPACECAST,

   /* Two operands and a predicate. */
   AIR_OP_ICMP,
   AIR_OP_FCMP,

   /* condition, if true, if false */
   AIR_OP_SELECT,
   /* vector, index */
   AIR_OP_EXTRACTELEMENT,
   /* vector, element, index */
   AIR_OP_INSERTELEMENT,
   /* vector, vector, mask: a constant vector of i32 */
   AIR_OP_SHUFFLEVECTOR,
   /* aggregate; indices[] */
   AIR_OP_EXTRACTVALUE,
   /* aggregate, member; indices[] */
   AIR_OP_INSERTVALUE,

   /* memory of the function's own, in address space 0, for one value of
    * source_type: the operand is how many, an i32 constant */
   AIR_OP_ALLOCA,
   /* pointer; the value's type is what is loaded */
   AIR_OP_LOAD,
   /* value, pointer */
   AIR_OP_STORE,
   /* pointer, index...; source_type says what the pointer points at */
   AIR_OP_GEP,
   /* callee, argument...; source_type is the function type */
   AIR_OP_CALL,
   /* value...; blocks[] says where each comes from */
   AIR_OP_PHI,

   /* Terminators. */
   /* blocks[0] */
   AIR_OP_BR,
   /* condition; blocks[0] if true, blocks[1] if false */
   AIR_OP_CONDBR,
   /* no operand, or the value returned */
   AIR_OP_RET,
   AIR_OP_UNREACHABLE,
};

/* Comparison predicates, with LLVM's numbers. */
enum air_predicate {
   AIR_FCMP_FALSE = 0,
   AIR_FCMP_OEQ = 1,
   AIR_FCMP_OGT = 2,
   AIR_FCMP_OGE = 3,
   AIR_FCMP_OLT = 4,
   AIR_FCMP_OLE = 5,
   AIR_FCMP_ONE = 6,
   AIR_FCMP_ORD = 7,
   AIR_FCMP_UNO = 8,
   AIR_FCMP_UEQ = 9,
   AIR_FCMP_UGT = 10,
   AIR_FCMP_UGE = 11,
   AIR_FCMP_ULT = 12,
   AIR_FCMP_ULE = 13,
   AIR_FCMP_UNE = 14,
   AIR_FCMP_TRUE = 15,
   AIR_ICMP_EQ = 32,
   AIR_ICMP_NE = 33,
   AIR_ICMP_UGT = 34,
   AIR_ICMP_UGE = 35,
   AIR_ICMP_ULT = 36,
   AIR_ICMP_ULE = 37,
   AIR_ICMP_SGT = 38,
   AIR_ICMP_SGE = 39,
   AIR_ICMP_SLT = 40,
   AIR_ICMP_SLE = 41,
};

/* Fast-math flags, as bits of their own. LLVMFastMathAll is AIR_FAST_ALL. */
#define AIR_FAST_REASSOC (1u << 0)
#define AIR_FAST_NNAN    (1u << 1)
#define AIR_FAST_NINF    (1u << 2)
#define AIR_FAST_NSZ     (1u << 3)
#define AIR_FAST_ARCP    (1u << 4)
#define AIR_FAST_CONTRACT (1u << 5)
#define AIR_FAST_AFN     (1u << 6)
#define AIR_FAST_ALL     0x7fu

/* An attribute of a function, of its result or of a parameter. */
enum air_attr_kind {
   /* With a type: an argument handed over as a pointer to a copy. */
   AIR_ATTR_BYVAL,
   AIR_ATTR_NOUNWIND,
   AIR_ATTR_WILLRETURN,
   AIR_ATTR_NOCAPTURE,
   AIR_ATTR_READONLY,
   AIR_ATTR_READNONE,
   AIR_ATTR_WRITEONLY,
   AIR_ATTR_CONVERGENT,
   AIR_ATTR_NOUNDEF,
   AIR_ATTR_ALWAYSINLINE,
   /* With a number: LLVM's memory effects. */
   AIR_ATTR_MEMORY,
   /* With a key and a value: "key"="value". */
   AIR_ATTR_STRING,
};

/* Where an attribute is: LLVM's C interface's numbers. */
#define AIR_ATTR_AT_FUNCTION  (~0u)
#define AIR_ATTR_AT_RESULT    0u
#define AIR_ATTR_AT_PARAM(i)  ((i) + 1u)

struct air_attr {
   unsigned at;
   enum air_attr_kind kind;
   struct air_type *type;
   uint64_t number;
   const char *key;
   const char *value;
};

struct air_attrs {
   struct air_attr *attrs;
   unsigned count;
};

struct air_block;
struct air_function;
struct air_global;

struct air_instr {
   enum air_op op;
   /* ICMP and FCMP. */
   enum air_predicate predicate;
   /* AIR_FAST_* on a float operation, an FCMP, a select or a call of a
    * float. */
   uint32_t fast_math;
   /* ALLOCA, LOAD and STORE: in bytes, 0 for none given. */
   uint32_t align;
   /* LOAD and STORE. */
   bool is_volatile;
   /* GEP. */
   bool inbounds;
   /* GEP: what the pointer points at. CALL: the callee's function type.
    * ALLOCA: what the memory holds. */
   struct air_type *source_type;

   struct air_value **operands;
   unsigned num_operands;
   /* EXTRACTVALUE and INSERTVALUE. */
   unsigned *indices;
   unsigned num_indices;
   /* PHI: one for each operand. BR and CONDBR: where to. */
   struct air_block **blocks;
   unsigned num_blocks;
   /* CALL. */
   struct air_attrs attrs;

   struct air_block *block;
   /* In the block's list. */
   struct list_head link;
};

struct air_value {
   enum air_value_kind kind;
   /* What it is. A STORE, a call of a function that returns void and a
    * terminator have the void type. */
   struct air_type *type;

   union {
      /* CONST_INT: the bits, zero-extended from the type's width. */
      uint64_t integer;
      /* CONST_FLOAT: the bits, of the type's width. */
      uint64_t float_bits;
      /* CONST_VECTOR and CONST_AGGREGATE. */
      struct {
         struct air_value **elements;
         unsigned count;
      } aggregate;
      /* CONST_CAST. */
      struct {
         enum air_op op;
         struct air_value *operand;
      } cast;
      /* FUNCTION. */
      struct air_function *function;
      /* GLOBAL. */
      struct air_global *global;
      /* ARGUMENT. */
      struct {
         struct air_function *function;
         unsigned index;
      } argument;
      /* INSTR. */
      struct air_instr instr;
   };

   /* The writer's number for it. */
   uint32_t index;
};

static inline bool
air_value_is_constant(const struct air_value *value)
{
   return value->kind <= AIR_VALUE_CONST_CAST;
}

/* Whether a constant is all zeroes. */
bool air_value_is_null(const struct air_value *value);

/* Constants. */
struct air_value *air_const_int(struct air_type *type, uint64_t value);
/* A float of the type's width, rounded to the nearest. */
struct air_value *air_const_float(struct air_type *type, double value);
struct air_value *air_const_float_bits(struct air_type *type, uint64_t bits);
/* Of an integer or a float a 0, of anything else zeroinitializer or null. */
struct air_value *air_const_null(struct air_type *type);
struct air_value *air_const_undef(struct air_type *type);
struct air_value *air_const_poison(struct air_type *type);
/* A vector of the elements' type. */
struct air_value *air_const_vector(struct air_value *const *elements,
                                   unsigned count);
/* A struct or an array of the type given. */
struct air_value *air_const_aggregate(struct air_type *type,
                                      struct air_value *const *elements,
                                      unsigned count);
struct air_value *air_const_cast(enum air_op op, struct air_value *value,
                                 struct air_type *type);

/* What an integer constant is, sign-extended if asked. */
uint64_t air_const_int_value(const struct air_value *value, bool sign);
/* What a float constant is, as a double. */
double air_const_float_value(const struct air_value *value);

/*
 * Metadata.
 */

enum air_md_kind {
   AIR_MD_STRING,
   /* A constant or a global, as metadata. */
   AIR_MD_VALUE,
   /* A tuple of other metadata, each of which may be NULL. */
   AIR_MD_NODE,
};

struct air_md {
   enum air_md_kind kind;
   union {
      struct {
         const char *bytes;
         size_t size;
      } string;
      struct air_value *value;
      struct {
         struct air_md **operands;
         unsigned count;
      } node;
   };

   /* The writer's number for it. */
   uint32_t index;
};

struct air_md *air_md_string(struct air_module *m, const char *bytes,
                             size_t size);
struct air_md *air_md_value(struct air_module *m, struct air_value *value);
struct air_md *air_md_node(struct air_module *m, struct air_md *const *operands,
                           unsigned count);

/* A named list of metadata nodes, !name = !{...}. */
struct air_named_md {
   const char *name;
   struct air_md **nodes;
   unsigned count;
   unsigned capacity;
   struct list_head link;
};

/* Adds a node to the list of that name, which is made at its first use. */
void air_named_md_add(struct air_module *m, const char *name,
                      struct air_md *node);

/*
 * Globals and functions.
 */

enum air_linkage {
   AIR_LINKAGE_EXTERNAL,
   AIR_LINKAGE_INTERNAL,
   AIR_LINKAGE_PRIVATE,
};

/* A global variable. */
struct air_global {
   struct air_value value;
   const char *name;
   /* What it holds. Its value's type is a pointer to its address space. */
   struct air_type *value_type;
   unsigned address_space;
   /* A constant, or NULL for one that is only declared. */
   struct air_value *initializer;
   bool constant;
   enum air_linkage linkage;
   /* Whether its address is of no meaning, only its content. */
   bool unnamed_addr;
   uint32_t align;
   struct list_head link;
};

struct air_global *air_add_global(struct air_module *m, const char *name,
                                  struct air_type *value_type,
                                  unsigned address_space);

struct air_block {
   struct air_function *function;
   /* struct air_value, by instr.link. */
   struct list_head instrs;
   /* In the function's list. */
   struct list_head link;
   /* The writer's number for it. */
   uint32_t index;
};

struct air_function {
   struct air_value value;
   const char *name;
   struct air_type *type;
   enum air_linkage linkage;
   /* One for each parameter, of kind ARGUMENT. */
   struct air_value **args;
   unsigned num_args;
   struct air_attrs attrs;
   /* Empty for a function that is only declared. */
   struct list_head blocks;
   struct list_head link;
};

/* A function, declared until a block is added to it. */
struct air_function *air_add_function(struct air_module *m, const char *name,
                                      struct air_type *type);
/* The function of that name, or NULL. */
struct air_function *air_get_function(struct air_module *m, const char *name);

static inline struct air_value *
air_function_param(struct air_function *function, unsigned index)
{
   return function->args[index];
}

static inline bool
air_function_is_declaration(const struct air_function *function)
{
   return list_is_empty(&function->blocks);
}

static inline struct air_type *
air_function_return_type(const struct air_function *function)
{
   return function->type->element;
}

void air_function_add_attr(struct air_function *function,
                           const struct air_attr *attr);

/* A block at the end of the function. */
struct air_block *air_append_block(struct air_function *function);

/* The block's last instruction if it is a terminator, or NULL. */
struct air_value *air_block_terminator(struct air_block *block);

static inline struct air_value *
air_instr_from_link(struct list_head *link)
{
   return list_entry(link, struct air_value, instr.link);
}

#define air_foreach_block(block, function)                                     \
   list_for_each_entry(struct air_block, block, &(function)->blocks, link)

#define air_foreach_instr(value, block)                                        \
   list_for_each_entry(struct air_value, value, &(block)->instrs, instr.link)

#define air_foreach_instr_safe(value, block)                                   \
   list_for_each_entry_safe(struct air_value, value, &(block)->instrs,       \
                            instr.link)

/*
 * The module.
 */

struct air_module {
   /* LLVM's module identifier and its source_filename. */
   const char *name;
   const char *triple;
   const char *data_layout;

   /* In the order they were made. */
   struct list_head types;
   struct list_head globals;
   struct list_head functions;
   struct list_head named_md;
};

/* A module, which is also the ralloc context everything in it lives in. */
struct air_module *air_module_create(const char *name);
void air_module_destroy(struct air_module *m);
void air_module_set_triple(struct air_module *m, const char *triple);
void air_module_set_data_layout(struct air_module *m, const char *layout);

/*
 * The builder. It puts each instruction at the end of its block, or before
 * an instruction, as LLVM's does.
 */

struct air_builder {
   struct air_module *module;
   struct air_block *block;
   /* NULL for the block's end. */
   struct air_value *before;
};

static inline void
air_position_at_end(struct air_builder *b, struct air_block *block)
{
   b->block = block;
   b->before = NULL;
}

static inline void
air_position_before(struct air_builder *b, struct air_value *instr)
{
   b->block = instr->instr.block;
   b->before = instr;
}

static inline struct air_block *
air_get_insert_block(const struct air_builder *b)
{
   return b->block;
}

struct air_value *air_build_binop(struct air_builder *b, enum air_op op,
                                  struct air_value *x, struct air_value *y);
/* sub 0, x */
struct air_value *air_build_neg(struct air_builder *b, struct air_value *x);
/* xor x, -1 */
struct air_value *air_build_not(struct air_builder *b, struct air_value *x);
struct air_value *air_build_fneg(struct air_builder *b, struct air_value *x);
struct air_value *air_build_cast(struct air_builder *b, enum air_op op,
                                 struct air_value *x, struct air_type *type);
struct air_value *air_build_icmp(struct air_builder *b,
                                 enum air_predicate predicate,
                                 struct air_value *x, struct air_value *y);
struct air_value *air_build_fcmp(struct air_builder *b,
                                 enum air_predicate predicate,
                                 struct air_value *x, struct air_value *y);
struct air_value *air_build_select(struct air_builder *b,
                                   struct air_value *condition,
                                   struct air_value *x, struct air_value *y);
struct air_value *air_build_extract_element(struct air_builder *b,
                                            struct air_value *vector,
                                            struct air_value *index);
struct air_value *air_build_insert_element(struct air_builder *b,
                                           struct air_value *vector,
                                           struct air_value *element,
                                           struct air_value *index);
struct air_value *air_build_shuffle_vector(struct air_builder *b,
                                           struct air_value *x,
                                           struct air_value *y,
                                           struct air_value *mask);
struct air_value *air_build_extract_value(struct air_builder *b,
                                          struct air_value *aggregate,
                                          unsigned index);
struct air_value *air_build_insert_value(struct air_builder *b,
                                         struct air_value *aggregate,
                                         struct air_value *member,
                                         unsigned index);
/* With the alignment in bytes; 0 for none. */
struct air_value *air_build_load(struct air_builder *b, struct air_type *type,
                                 struct air_value *pointer, unsigned align);
struct air_value *air_build_store(struct air_builder *b, struct air_value *value,
                                  struct air_value *pointer, unsigned align);
/* Memory of the function's own for one value of a type, a pointer in address
 * space 0. LLVM wants it in the entry block. */
struct air_value *air_build_alloca(struct air_builder *b, struct air_type *type,
                                   unsigned align);
struct air_value *air_build_gep(struct air_builder *b,
                                struct air_type *source_type,
                                struct air_value *pointer,
                                struct air_value *const *indices,
                                unsigned count);
struct air_value *air_build_call(struct air_builder *b,
                                 struct air_type *function_type,
                                 struct air_function *callee,
                                 struct air_value *const *args, unsigned count);
struct air_value *air_build_phi(struct air_builder *b, struct air_type *type);
void air_phi_add_incoming(struct air_value *phi, struct air_value *value,
                          struct air_block *from);
struct air_value *air_build_br(struct air_builder *b, struct air_block *to);
struct air_value *air_build_cond_br(struct air_builder *b,
                                    struct air_value *condition,
                                    struct air_block *if_true,
                                    struct air_block *if_false);
/* value may be NULL: ret void. */
struct air_value *air_build_ret(struct air_builder *b, struct air_value *value);
struct air_value *air_build_unreachable(struct air_builder *b);

static inline void
air_set_fast_math(struct air_value *instr, uint32_t flags)
{
   instr->instr.fast_math = flags;
}

static inline void
air_set_alignment(struct air_value *instr, unsigned align)
{
   instr->instr.align = align;
}

/* Replaces an instruction's operand. */
static inline void
air_set_operand(struct air_value *instr, unsigned index,
                struct air_value *value)
{
   instr->instr.operands[index] = value;
}

/*
 * The bitcode.
 */

/* Checks that the module is whole: every block ends in one terminator,
 * operands have the types their instructions want. Returns false with a
 * line in *error, which the caller frees. */
bool air_module_check(const struct air_module *m, char **error);

/* Writes the module as LLVM's bitcode behind the wrapper header that LLVM
 * writes for a Darwin target. On success *data is malloc'ed bytes of *size. */
bool air_write_bitcode(const struct air_module *m, void **data, size_t *size,
                       char **error);

#ifdef __cplusplus
}
#endif

#endif
