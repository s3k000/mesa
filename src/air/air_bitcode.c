/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * The form of air_ir.h written as LLVM's bitcode, with no LLVM.
 *
 * The bitstream and the records are what LLVM's documentation of the format
 * and its public reader and writer describe, version 2 of the module: values
 * numbered relative to the instruction, names in a string table. Which
 * records a module has was held against what LLVM 23 and Apple's public
 * compiler write for the same shaders (llvm-bcanalyzer --dump).
 *
 * Records are written without abbreviations, which every reader takes,
 * except where the format needs one: a blob (the string table, the metadata
 * strings) and a field that is filled in later (the offset of the symbol
 * table). Constants are numbered once each: the writer finds equal ones. A
 * vector of integers or floats is written element by element, as a DATA
 * record, never as one element under the vector's type; a vector of i1 is an
 * AGGREGATE of its elements, as LLVM reads no DATA record of that element.
 */

#include "air_ir.h"

#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/hash_table.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"

/*
 * Block ids and record codes, LLVM's numbers (LLVMBitCodes.h).
 */
enum {
   BLOCK_MODULE = 8,
   BLOCK_PARAMATTR = 9,
   BLOCK_PARAMATTR_GROUP = 10,
   BLOCK_CONSTANTS = 11,
   BLOCK_FUNCTION = 12,
   BLOCK_IDENTIFICATION = 13,
   BLOCK_VALUE_SYMTAB = 14,
   BLOCK_METADATA = 15,
   BLOCK_TYPE = 17,
   BLOCK_STRTAB = 23,
};

enum {
   IDENTIFICATION_STRING = 1,
   IDENTIFICATION_EPOCH = 2,

   MODULE_VERSION = 1,
   MODULE_TRIPLE = 2,
   MODULE_DATALAYOUT = 3,
   MODULE_GLOBALVAR = 7,
   MODULE_FUNCTION = 8,
   MODULE_VSTOFFSET = 13,
   MODULE_SOURCE_FILENAME = 16,

   PARAMATTR_ENTRY = 2,
   PARAMATTR_GRP_ENTRY = 3,

   TYPE_NUMENTRY = 1,
   TYPE_VOID = 2,
   TYPE_FLOAT = 3,
   TYPE_DOUBLE = 4,
   TYPE_LABEL = 5,
   TYPE_OPAQUE = 6,
   TYPE_INTEGER = 7,
   TYPE_POINTER = 8,
   TYPE_HALF = 10,
   TYPE_ARRAY = 11,
   TYPE_VECTOR = 12,
   TYPE_METADATA = 16,
   TYPE_STRUCT_ANON = 18,
   TYPE_STRUCT_NAME = 19,
   TYPE_FUNCTION = 21,
   TYPE_OPAQUE_POINTER = 25,

   CST_SETTYPE = 1,
   CST_NULL = 2,
   CST_UNDEF = 3,
   CST_INTEGER = 4,
   CST_FLOAT = 6,
   CST_AGGREGATE = 7,
   CST_CE_CAST = 11,
   CST_DATA = 22,
   CST_POISON = 26,

   METADATA_VALUE = 2,
   METADATA_NODE = 3,
   METADATA_NAME = 4,
   METADATA_NAMED_NODE = 10,
   METADATA_STRINGS = 35,

   FUNC_DECLAREBLOCKS = 1,
   FUNC_INST_BINOP = 2,
   FUNC_INST_CAST = 3,
   FUNC_INST_EXTRACTELT = 6,
   FUNC_INST_INSERTELT = 7,
   FUNC_INST_SHUFFLEVEC = 8,
   FUNC_INST_RET = 10,
   FUNC_INST_BR = 11,
   FUNC_INST_UNREACHABLE = 15,
   FUNC_INST_PHI = 16,
   FUNC_INST_ALLOCA = 19,
   FUNC_INST_LOAD = 20,
   FUNC_INST_EXTRACTVAL = 26,
   FUNC_INST_INSERTVAL = 27,
   FUNC_INST_CMP2 = 28,
   FUNC_INST_VSELECT = 29,
   FUNC_INST_CALL = 34,
   FUNC_INST_GEP = 43,
   FUNC_INST_STORE = 44,
   FUNC_INST_UNOP = 56,

   VST_FNENTRY = 3,

   STRTAB_BLOB = 1,
};

/* Attribute kinds, LLVM's numbers. */
enum {
   ATTR_KIND_ALWAYS_INLINE = 2,
   ATTR_KIND_BY_VAL = 3,
   ATTR_KIND_NO_CAPTURE = 11,
   ATTR_KIND_NO_UNWIND = 18,
   ATTR_KIND_READ_NONE = 20,
   ATTR_KIND_READ_ONLY = 21,
   ATTR_KIND_CONVERGENT = 43,
   ATTR_KIND_WRITEONLY = 52,
   ATTR_KIND_WILLRETURN = 61,
   ATTR_KIND_NOUNDEF = 68,
   ATTR_KIND_MEMORY = 86,
};

/* The abbreviation ids every block has. */
enum {
   END_BLOCK = 0,
   ENTER_SUBBLOCK = 1,
   DEFINE_ABBREV = 2,
   UNABBREV_RECORD = 3,
   FIRST_ABBREV = 4,
};

/*
 * The bitstream.
 */

enum abbrev_kind {
   ABBREV_LITERAL,
   ABBREV_FIXED = 1,
   ABBREV_VBR = 2,
   ABBREV_ARRAY = 3,
   ABBREV_CHAR6 = 4,
   ABBREV_BLOB = 5,
};

struct abbrev_op {
   enum abbrev_kind kind;
   uint64_t value;
};

struct abbrev {
   struct abbrev_op ops[4];
   unsigned count;
};

struct block {
   unsigned abbrev_width;
   /* Where the block's length, in words, is to be written. */
   uint64_t length_at;
   unsigned next_abbrev;
};

struct writer {
   struct util_dynarray bytes;
   uint64_t acc;
   unsigned acc_bits;
   struct block blocks[8];
   unsigned depth;
   /* Where the bitcode starts, after the wrapper's header. */
   size_t start;
   bool failed;
};

static uint64_t
bit_position(const struct writer *w)
{
   return (uint64_t)(w->bytes.size - w->start) * 8 + w->acc_bits;
}

static void
emit(struct writer *w, uint64_t value, unsigned width)
{
   assert(width <= 32);
   if (!width)
      return;
   assert(width == 64 || value < (1ull << width));
   w->acc |= value << w->acc_bits;
   w->acc_bits += width;
   while (w->acc_bits >= 8) {
      util_dynarray_append_typed(&w->bytes, uint8_t, w->acc & 0xff);
      w->acc >>= 8;
      w->acc_bits -= 8;
   }
}

static void
emit_vbr(struct writer *w, uint64_t value, unsigned width)
{
   uint64_t high = 1ull << (width - 1);
   while (value >= high) {
      emit(w, (value & (high - 1)) | high, width);
      value >>= width - 1;
   }
   emit(w, value, width);
}

static void
align32(struct writer *w)
{
   while (bit_position(w) % 32)
      emit(w, 0, 1);
}

/* Writes a field of up to 32 bits that was written before. */
static void
backpatch(struct writer *w, uint64_t bit, uint32_t value, unsigned width)
{
   uint8_t *data = (uint8_t *)w->bytes.data + w->start;
   assert(bit + width <= (uint64_t)(w->bytes.size - w->start) * 8);
   for (unsigned i = 0; i < width; i++) {
      uint64_t at = bit + i;
      uint8_t mask = 1u << (at % 8);
      if ((value >> i) & 1)
         data[at / 8] |= mask;
      else
         data[at / 8] &= ~mask;
   }
}

static struct block *
current(struct writer *w)
{
   return &w->blocks[w->depth - 1];
}

static void
enter_block(struct writer *w, unsigned id, unsigned abbrev_width)
{
   unsigned width = w->depth ? current(w)->abbrev_width : 2;
   emit(w, ENTER_SUBBLOCK, width);
   emit_vbr(w, id, 8);
   emit_vbr(w, abbrev_width, 4);
   align32(w);
   assert(w->depth < ARRAY_SIZE(w->blocks));
   struct block *b = &w->blocks[w->depth++];
   b->abbrev_width = abbrev_width;
   b->length_at = bit_position(w);
   b->next_abbrev = FIRST_ABBREV;
   emit(w, 0, 32);
}

static void
exit_block(struct writer *w)
{
   struct block *b = current(w);
   emit(w, END_BLOCK, b->abbrev_width);
   align32(w);
   uint64_t words = (bit_position(w) - b->length_at) / 32 - 1;
   backpatch(w, b->length_at, words, 32);
   w->depth--;
}

static unsigned
define_abbrev(struct writer *w, const struct abbrev *a)
{
   emit(w, DEFINE_ABBREV, current(w)->abbrev_width);
   emit_vbr(w, a->count, 5);
   for (unsigned i = 0; i < a->count; i++) {
      const struct abbrev_op *op = &a->ops[i];
      emit(w, op->kind == ABBREV_LITERAL, 1);
      if (op->kind == ABBREV_LITERAL) {
         emit_vbr(w, op->value, 8);
      } else {
         emit(w, op->kind, 3);
         if (op->kind == ABBREV_FIXED || op->kind == ABBREV_VBR)
            emit_vbr(w, op->value, 5);
      }
   }
   return current(w)->next_abbrev++;
}

/* A record of 64-bit values that grows. */
struct record {
   uint64_t *values;
   unsigned count;
   unsigned capacity;
};

static void
push(struct record *r, uint64_t value)
{
   if (r->count == r->capacity) {
      r->capacity = MAX2(64, r->capacity * 2);
      r->values = realloc(r->values, r->capacity * sizeof(r->values[0]));
   }
   r->values[r->count++] = value;
}

static void
push_signed(struct record *r, int64_t value)
{
   push(r, value >= 0 ? (uint64_t)value << 1 : ((uint64_t)-value << 1) | 1);
}

static void
push_string(struct record *r, const char *text, size_t size)
{
   for (size_t i = 0; i < size; i++)
      push(r, (uint8_t)text[i]);
}

static void
emit_record(struct writer *w, unsigned code, struct record *r)
{
   emit(w, UNABBREV_RECORD, current(w)->abbrev_width);
   emit_vbr(w, code, 6);
   emit_vbr(w, r->count, 6);
   for (unsigned i = 0; i < r->count; i++)
      emit_vbr(w, r->values[i], 6);
   r->count = 0;
}

static void
emit_blob(struct writer *w, const void *data, size_t size)
{
   emit_vbr(w, size, 6);
   align32(w);
   const uint8_t *bytes = data;
   for (size_t i = 0; i < size; i++)
      emit(w, bytes[i], 8);
   align32(w);
}

/*
 * Numbering: types, values, metadata, attributes.
 */

struct ctx {
   const struct air_module *m;
   struct writer w;
   struct record r;
   void *mem;
   char *error;

   /* Module-level values: globals, functions, then constants. */
   unsigned num_globals;
   struct util_dynarray module_constants; /* struct air_value * */
   struct hash_table *module_ids;         /* canonical constant -> id + 1 */

   /* Of the function being written. */
   struct util_dynarray function_constants;
   struct hash_table *function_ids;
   unsigned first_instr_id;

   /* Metadata, strings first. */
   struct util_dynarray md_strings; /* struct air_md * */
   struct util_dynarray md_nodes;
   struct hash_table *md_ids; /* struct air_md * -> id + 1 */

   /* Attribute groups and lists. */
   struct util_dynarray groups; /* struct group */
   struct util_dynarray lists;  /* struct attr_list */

   /* The string table. */
   struct util_dynarray strtab;

   /* Word offsets of the function blocks, by function. */
   struct hash_table *function_offsets;
};

static bool PRINTFLIKE(2, 3)
fail(struct ctx *c, const char *format, ...)
{
   if (c->error)
      return false;
   va_list args;
   va_start(args, format);
   if (vasprintf(&c->error, format, args) < 0)
      c->error = NULL;
   va_end(args);
   return false;
}

/* Constants are equal by what they hold: their kind, their type and their
 * bits, or the elements they are made of. */
static uint32_t
const_hash(const void *key)
{
   const struct air_value *v = key;
   uint32_t h = v->kind * 0x9e3779b1u ^ (uint32_t)(uintptr_t)v->type;
   switch (v->kind) {
   case AIR_VALUE_CONST_INT:
   case AIR_VALUE_CONST_FLOAT:
      h ^= (uint32_t)v->integer * 0x85ebca6bu ^ (uint32_t)(v->integer >> 32);
      break;
   case AIR_VALUE_CONST_VECTOR:
   case AIR_VALUE_CONST_AGGREGATE:
      for (unsigned i = 0; i < v->aggregate.count; i++)
         h = h * 31 + const_hash(v->aggregate.elements[i]);
      break;
   case AIR_VALUE_CONST_CAST:
      h = h * 31 + v->cast.op;
      h = h * 31 + (air_value_is_constant(v->cast.operand)
                       ? const_hash(v->cast.operand)
                       : (uint32_t)(uintptr_t)v->cast.operand);
      break;
   default:
      break;
   }
   return h;
}

static bool
const_equal(const void *ka, const void *kb)
{
   const struct air_value *a = ka, *b = kb;
   if (a == b)
      return true;
   if (a->kind != b->kind || a->type != b->type)
      return false;
   switch (a->kind) {
   case AIR_VALUE_CONST_INT:
   case AIR_VALUE_CONST_FLOAT:
      return a->integer == b->integer;
   case AIR_VALUE_CONST_VECTOR:
   case AIR_VALUE_CONST_AGGREGATE:
      if (a->aggregate.count != b->aggregate.count)
         return false;
      for (unsigned i = 0; i < a->aggregate.count; i++) {
         if (!const_equal(a->aggregate.elements[i], b->aggregate.elements[i]))
            return false;
      }
      return true;
   case AIR_VALUE_CONST_CAST:
      if (a->cast.op != b->cast.op)
         return false;
      if (air_value_is_constant(a->cast.operand) &&
          air_value_is_constant(b->cast.operand))
         return const_equal(a->cast.operand, b->cast.operand);
      return a->cast.operand == b->cast.operand;
   default:
      return true;
   }
}

/* What LLVM keeps as a zero value: written as one NULL record. */
static bool
is_null_record(const struct air_value *v)
{
   switch (v->kind) {
   case AIR_VALUE_CONST_NULL:
      return true;
   case AIR_VALUE_CONST_INT:
   case AIR_VALUE_CONST_FLOAT:
   case AIR_VALUE_CONST_VECTOR:
   case AIR_VALUE_CONST_AGGREGATE:
      return air_value_is_null(v);
   default:
      return false;
   }
}

static bool
is_simple_element(const struct air_value *v)
{
   return v->kind == AIR_VALUE_CONST_INT || v->kind == AIR_VALUE_CONST_FLOAT;
}

/* What is written as one DATA record, the elements' bits one after the
 * other: a vector of integers or floats, and an array of them, which is how
 * Apple's public compiler writes a shader's constant table (`constant uint
 * table[1024]` is one record of 1024 numbers). An array of vectors is an
 * AGGREGATE of such records there, and here. So is a vector of i1, the
 * constant mask of a select or of a comparison's result: LLVM has it as
 * elements, and its reader refuses a DATA record of them ("Invalid type for
 * value"), which Metal tells of only when a pipeline is built from the
 * library. */
static bool
is_data_record(const struct air_value *v)
{
   if (v->kind == AIR_VALUE_CONST_AGGREGATE) {
      if (v->type->kind != AIR_TYPE_ARRAY)
         return false;
   } else if (v->kind != AIR_VALUE_CONST_VECTOR) {
      return false;
   }
   /* LLVM reads such a record for these elements and no others. */
   const struct air_type *e = v->type->element;
   if (!(air_type_is_float(e) ||
         (e->kind == AIR_TYPE_INT &&
          (e->n == 8 || e->n == 16 || e->n == 32 || e->n == 64))))
      return false;
   for (unsigned i = 0; i < v->aggregate.count; i++) {
      if (!is_simple_element(v->aggregate.elements[i]))
         return false;
   }
   return true;
}

/* A vector LLVM would have as all undef or all poison. */
static enum air_value_kind
uniform_kind(const struct air_value *v)
{
   if (v->kind != AIR_VALUE_CONST_VECTOR &&
       v->kind != AIR_VALUE_CONST_AGGREGATE)
      return v->kind;
   if (!v->aggregate.count)
      return v->kind;
   enum air_value_kind kind = uniform_kind(v->aggregate.elements[0]);
   if (kind != AIR_VALUE_CONST_UNDEF && kind != AIR_VALUE_CONST_POISON)
      return v->kind;
   for (unsigned i = 1; i < v->aggregate.count; i++) {
      if (uniform_kind(v->aggregate.elements[i]) != kind)
         return v->kind;
   }
   return kind;
}

/* Adds a constant and what it is made of, operands first. Returns false if
 * it was there already, in the module or here. */
static void
add_constant(struct ctx *c, struct air_value *v, struct hash_table *ids,
             struct util_dynarray *list)
{
   if (!air_value_is_constant(v))
      return;
   if (_mesa_hash_table_search(c->module_ids, v) ||
       (ids != c->module_ids && _mesa_hash_table_search(ids, v)))
      return;

   /* Only what is written as elements needs its elements numbered. */
   if ((v->kind == AIR_VALUE_CONST_VECTOR ||
        v->kind == AIR_VALUE_CONST_AGGREGATE) &&
       !is_null_record(v) && uniform_kind(v) == v->kind) {
      if (!is_data_record(v)) {
         for (unsigned i = 0; i < v->aggregate.count; i++)
            add_constant(c, v->aggregate.elements[i], ids, list);
      }
   }
   if (v->kind == AIR_VALUE_CONST_CAST)
      add_constant(c, v->cast.operand, ids, list);

   if (_mesa_hash_table_search(ids, v))
      return;
   _mesa_hash_table_insert(ids, v, NULL);
   util_dynarray_append_typed(list, struct air_value *, v);
}

/* Numbers a list of constants from first on, grouped by type as LLVM's
 * reader expects a SETTYPE before each run. */
static void
number_constants(struct ctx *c, struct util_dynarray *list,
                 struct hash_table *ids, unsigned first)
{
   unsigned count = util_dynarray_num_elements(list, struct air_value *);
   struct air_value **values = list->data;
   struct air_value **sorted = ralloc_array(c->mem, struct air_value *,
                                            MAX2(count, 1));
   unsigned n = 0;

   /* By type, in the order the types were made: stable. */
   list_for_each_entry(struct air_type, type, &c->m->types, link) {
      for (unsigned i = 0; i < count; i++) {
         if (values[i]->type == type)
            sorted[n++] = values[i];
      }
   }
   assert(n == count);
   memcpy(values, sorted, count * sizeof(values[0]));
   for (unsigned i = 0; i < count; i++) {
      struct hash_entry *entry = _mesa_hash_table_search(ids, values[i]);
      entry->data = (void *)(uintptr_t)(first + i + 1);
   }
}

static unsigned
value_id(struct ctx *c, const struct air_value *v)
{
   switch (v->kind) {
   case AIR_VALUE_FUNCTION:
   case AIR_VALUE_GLOBAL:
   case AIR_VALUE_ARGUMENT:
   case AIR_VALUE_INSTR:
      return v->index;
   default: {
      struct hash_entry *entry = _mesa_hash_table_search(c->module_ids, v);
      if (!entry && c->function_ids)
         entry = _mesa_hash_table_search(c->function_ids, v);
      if (!entry || !entry->data) {
         fail(c, "a constant that was not numbered");
         return 0;
      }
      return (uintptr_t)entry->data - 1;
   }
   }
}

static unsigned
type_id(const struct air_type *type)
{
   return type->index;
}

/* Metadata, numbered strings first and then the rest, operands before the
 * nodes that hold them. */
static void
add_md(struct ctx *c, struct air_md *md)
{
   if (!md || _mesa_hash_table_search(c->md_ids, md))
      return;
   _mesa_hash_table_insert(c->md_ids, md, NULL);
   switch (md->kind) {
   case AIR_MD_STRING:
      util_dynarray_append_typed(&c->md_strings, struct air_md *, md);
      return;
   case AIR_MD_VALUE:
      add_constant(c, md->value, c->module_ids, &c->module_constants);
      break;
   case AIR_MD_NODE:
      for (unsigned i = 0; i < md->node.count; i++)
         add_md(c, md->node.operands[i]);
      break;
   }
   util_dynarray_append_typed(&c->md_nodes, struct air_md *, md);
}

static unsigned
md_id(struct ctx *c, const struct air_md *md)
{
   struct hash_entry *entry = _mesa_hash_table_search(c->md_ids, md);
   assert(entry && entry->data);
   return (uintptr_t)entry->data - 1;
}

static void
number_md(struct ctx *c)
{
   unsigned id = 0;
   util_dynarray_foreach(&c->md_strings, struct air_md *, md)
      _mesa_hash_table_search(c->md_ids, *md)->data = (void *)(uintptr_t)++id;
   util_dynarray_foreach(&c->md_nodes, struct air_md *, md)
      _mesa_hash_table_search(c->md_ids, *md)->data = (void *)(uintptr_t)++id;
}

/* An attribute group: the attributes of one place of one function. */
struct group {
   unsigned at;
   struct air_attr *attrs;
   unsigned count;
};

struct attr_list {
   unsigned groups[16];
   unsigned count;
};

static bool
attr_equal(const struct air_attr *a, const struct air_attr *b)
{
   return a->kind == b->kind && a->type == b->type && a->number == b->number &&
          !strcmp(a->key ? a->key : "", b->key ? b->key : "") &&
          !strcmp(a->value ? a->value : "", b->value ? b->value : "");
}

/* The group's id, from 1 on. */
static unsigned
add_group(struct ctx *c, unsigned at, struct air_attr *attrs, unsigned count)
{
   unsigned id = 1;
   util_dynarray_foreach(&c->groups, struct group, g) {
      bool same = g->at == at && g->count == count;
      for (unsigned i = 0; same && i < count; i++)
         same = attr_equal(&g->attrs[i], &attrs[i]);
      if (same)
         return id;
      id++;
   }
   struct group g = {at, attrs, count};
   util_dynarray_append_typed(&c->groups, struct group, g);
   return id;
}

/* The list's number for a function's or a call's attributes: 0 for none,
 * else from 1 on. In LLVM's order of places: the function, its result, its
 * parameters. */
static unsigned
add_attrs(struct ctx *c, const struct air_attrs *attrs)
{
   if (!attrs->count)
      return 0;

   struct attr_list list = {0};
   unsigned places[16];
   unsigned num_places = 0;
   for (unsigned i = 0; i < attrs->count; i++) {
      bool seen = false;
      for (unsigned j = 0; j < num_places; j++)
         seen |= places[j] == attrs->attrs[i].at;
      if (!seen && num_places < ARRAY_SIZE(places))
         places[num_places++] = attrs->attrs[i].at;
   }
   /* The function's place first, then by number. */
   for (unsigned i = 0; i < num_places; i++) {
      for (unsigned j = i + 1; j < num_places; j++) {
         unsigned a = places[i] + 1, b = places[j] + 1;
         if (b < a) {
            unsigned t = places[i];
            places[i] = places[j];
            places[j] = t;
         }
      }
   }
   for (unsigned p = 0; p < num_places; p++) {
      struct air_attr *in_place =
         ralloc_array(c->mem, struct air_attr, attrs->count);
      unsigned count = 0;
      for (unsigned i = 0; i < attrs->count; i++) {
         if (attrs->attrs[i].at == places[p])
            in_place[count++] = attrs->attrs[i];
      }
      list.groups[list.count++] = add_group(c, places[p], in_place, count);
   }

   unsigned id = 1;
   util_dynarray_foreach(&c->lists, struct attr_list, l) {
      if (l->count == list.count &&
          !memcmp(l->groups, list.groups, list.count * sizeof(list.groups[0])))
         return id;
      id++;
   }
   util_dynarray_append_typed(&c->lists, struct attr_list, list);
   return id;
}

static unsigned
attr_kind_code(enum air_attr_kind kind)
{
   switch (kind) {
   case AIR_ATTR_BYVAL:
      return ATTR_KIND_BY_VAL;
   case AIR_ATTR_NOUNWIND:
      return ATTR_KIND_NO_UNWIND;
   case AIR_ATTR_WILLRETURN:
      return ATTR_KIND_WILLRETURN;
   case AIR_ATTR_NOCAPTURE:
      return ATTR_KIND_NO_CAPTURE;
   case AIR_ATTR_READONLY:
      return ATTR_KIND_READ_ONLY;
   case AIR_ATTR_READNONE:
      return ATTR_KIND_READ_NONE;
   case AIR_ATTR_WRITEONLY:
      return ATTR_KIND_WRITEONLY;
   case AIR_ATTR_CONVERGENT:
      return ATTR_KIND_CONVERGENT;
   case AIR_ATTR_NOUNDEF:
      return ATTR_KIND_NOUNDEF;
   case AIR_ATTR_ALWAYSINLINE:
      return ATTR_KIND_ALWAYS_INLINE;
   case AIR_ATTR_MEMORY:
      return ATTR_KIND_MEMORY;
   default:
      return 0;
   }
}

static uint32_t
add_to_strtab(struct ctx *c, const char *name)
{
   uint32_t offset = c->strtab.size;
   size_t size = strlen(name);
   memcpy(util_dynarray_grow_bytes(&c->strtab, 1, MAX2(size, 1)), name, size);
   c->strtab.size = offset + size;
   return offset;
}

static unsigned
encoded_linkage(enum air_linkage linkage)
{
   switch (linkage) {
   case AIR_LINKAGE_INTERNAL:
      return 3;
   case AIR_LINKAGE_PRIVATE:
      return 9;
   default:
      return 0;
   }
}

static unsigned
encoded_align(unsigned bytes)
{
   if (!bytes)
      return 0;
   unsigned log = 0;
   while ((1u << log) < bytes)
      log++;
   return log + 1;
}

/*
 * The blocks.
 */

static void
write_string_record(struct ctx *c, unsigned code, const char *text)
{
   push_string(&c->r, text, strlen(text));
   emit_record(&c->w, code, &c->r);
}

static void
write_identification(struct ctx *c)
{
   enter_block(&c->w, BLOCK_IDENTIFICATION, 5);
   write_string_record(c, IDENTIFICATION_STRING, "Mesa air");
   push(&c->r, 0);
   emit_record(&c->w, IDENTIFICATION_EPOCH, &c->r);
   exit_block(&c->w);
}

static void
write_types(struct ctx *c)
{
   unsigned count = 0;
   list_for_each_entry(struct air_type, type, &c->m->types, link)
      type->index = count++;

   enter_block(&c->w, BLOCK_TYPE, 4);
   push(&c->r, count);
   emit_record(&c->w, TYPE_NUMENTRY, &c->r);

   list_for_each_entry(struct air_type, type, &c->m->types, link) {
      unsigned code = 0;
      switch (type->kind) {
      case AIR_TYPE_VOID:
         code = TYPE_VOID;
         break;
      case AIR_TYPE_HALF:
         code = TYPE_HALF;
         break;
      case AIR_TYPE_FLOAT:
         code = TYPE_FLOAT;
         break;
      case AIR_TYPE_DOUBLE:
         code = TYPE_DOUBLE;
         break;
      case AIR_TYPE_LABEL:
         code = TYPE_LABEL;
         break;
      case AIR_TYPE_METADATA:
         code = TYPE_METADATA;
         break;
      case AIR_TYPE_INT:
         code = TYPE_INTEGER;
         push(&c->r, type->n);
         break;
      case AIR_TYPE_POINTER:
         if (type->element) {
            code = TYPE_POINTER;
            push(&c->r, type_id(type->element));
         } else {
            code = TYPE_OPAQUE_POINTER;
         }
         push(&c->r, type->n);
         break;
      case AIR_TYPE_OPAQUE_STRUCT:
         /* Its name in a record of its own first, then the type. */
         for (const char *ch = type->name; *ch; ch++)
            push(&c->r, (uint8_t)*ch);
         emit_record(&c->w, TYPE_STRUCT_NAME, &c->r);
         code = TYPE_OPAQUE;
         push(&c->r, 0);
         break;
      case AIR_TYPE_VECTOR:
      case AIR_TYPE_ARRAY:
         code = type->kind == AIR_TYPE_VECTOR ? TYPE_VECTOR : TYPE_ARRAY;
         push(&c->r, type->n);
         push(&c->r, type_id(type->element));
         break;
      case AIR_TYPE_STRUCT:
         code = TYPE_STRUCT_ANON;
         push(&c->r, type->packed);
         for (unsigned i = 0; i < type->n; i++)
            push(&c->r, type_id(type->members[i]));
         break;
      case AIR_TYPE_FUNCTION:
         code = TYPE_FUNCTION;
         push(&c->r, type->vararg);
         push(&c->r, type_id(type->element));
         for (unsigned i = 0; i < type->n; i++)
            push(&c->r, type_id(type->members[i]));
         break;
      }
      emit_record(&c->w, code, &c->r);
   }
   exit_block(&c->w);
}

static void
write_attributes(struct ctx *c)
{
   if (!c->groups.size)
      return;

   enter_block(&c->w, BLOCK_PARAMATTR_GROUP, 3);
   unsigned id = 1;
   util_dynarray_foreach(&c->groups, struct group, g) {
      push(&c->r, id++);
      push(&c->r, g->at);
      for (unsigned i = 0; i < g->count; i++) {
         const struct air_attr *a = &g->attrs[i];
         switch (a->kind) {
         case AIR_ATTR_STRING:
            push(&c->r, a->value && a->value[0] ? 4 : 3);
            push_string(&c->r, a->key, strlen(a->key));
            push(&c->r, 0);
            if (a->value && a->value[0]) {
               push_string(&c->r, a->value, strlen(a->value));
               push(&c->r, 0);
            }
            break;
         case AIR_ATTR_MEMORY:
            push(&c->r, 1);
            push(&c->r, ATTR_KIND_MEMORY);
            /* The version of the memory effects' encoding, as LLVM 23
             * writes it. */
            push(&c->r, (2ull << 56) | a->number);
            break;
         case AIR_ATTR_BYVAL:
            push(&c->r, a->type ? 6 : 5);
            push(&c->r, ATTR_KIND_BY_VAL);
            if (a->type)
               push(&c->r, type_id(a->type));
            break;
         default:
            push(&c->r, 0);
            push(&c->r, attr_kind_code(a->kind));
            break;
         }
      }
      emit_record(&c->w, PARAMATTR_GRP_ENTRY, &c->r);
   }
   exit_block(&c->w);

   enter_block(&c->w, BLOCK_PARAMATTR, 3);
   util_dynarray_foreach(&c->lists, struct attr_list, l) {
      for (unsigned i = 0; i < l->count; i++)
         push(&c->r, l->groups[i]);
      emit_record(&c->w, PARAMATTR_ENTRY, &c->r);
   }
   exit_block(&c->w);
}

/* Returns where the symbol table's offset is to be written. */
static uint64_t
write_module_info(struct ctx *c)
{
   if (c->m->triple[0])
      write_string_record(c, MODULE_TRIPLE, c->m->triple);
   if (c->m->data_layout[0])
      write_string_record(c, MODULE_DATALAYOUT, c->m->data_layout);
   write_string_record(c, MODULE_SOURCE_FILENAME, c->m->name);

   list_for_each_entry(struct air_global, g, &c->m->globals, link) {
      /* [strtab offset, size, type, isconst | explicit type | address
       *  space, initid, linkage, alignment, section, visibility,
       *  threadlocal, unnamed_addr] */
      push(&c->r, add_to_strtab(c, g->name));
      push(&c->r, strlen(g->name));
      push(&c->r, type_id(g->value_type));
      push(&c->r, g->address_space << 2 | 2 | g->constant);
      push(&c->r, g->initializer ? value_id(c, g->initializer) + 1 : 0);
      push(&c->r, encoded_linkage(g->linkage));
      push(&c->r, encoded_align(g->align));
      push(&c->r, 0);
      if (g->unnamed_addr) {
         push(&c->r, 0);
         push(&c->r, 0);
         push(&c->r, 1);
      }
      emit_record(&c->w, MODULE_GLOBALVAR, &c->r);
   }

   list_for_each_entry(struct air_function, f, &c->m->functions, link) {
      /* [strtab offset, size, type, callingconv, isproto, linkage,
       *  paramattrs, alignment, section, visibility, gc, unnamed_addr,
       *  prologuedata, dllstorageclass, comdat, prefixdata, personality,
       *  dso_local, addrspace, partition offset, partition size]: the 21
       * fields Apple's compiler writes. */
      push(&c->r, add_to_strtab(c, f->name));
      push(&c->r, strlen(f->name));
      push(&c->r, type_id(f->type));
      push(&c->r, 0);
      push(&c->r, air_function_is_declaration(f));
      push(&c->r, encoded_linkage(f->linkage));
      push(&c->r, add_attrs(c, &f->attrs));
      for (unsigned i = 0; i < 12; i++)
         push(&c->r, 0);
      push(&c->r, 0);
      push(&c->r, 0);
      emit_record(&c->w, MODULE_FUNCTION, &c->r);
   }

   /* The offset of the module's symbol table, a fixed field of 32 bits so
    * that it can be written once that is known. */
   struct abbrev a = {{{ABBREV_LITERAL, MODULE_VSTOFFSET}, {ABBREV_FIXED, 32}},
                      2};
   unsigned id = define_abbrev(&c->w, &a);
   emit(&c->w, id, current(&c->w)->abbrev_width);
   uint64_t at = bit_position(&c->w);
   emit(&c->w, 0, 32);
   return at;
}

static void
write_constant(struct ctx *c, struct air_value *v)
{
   if (is_null_record(v)) {
      emit_record(&c->w, CST_NULL, &c->r);
      return;
   }
   switch (uniform_kind(v)) {
   case AIR_VALUE_CONST_UNDEF:
      emit_record(&c->w, CST_UNDEF, &c->r);
      return;
   case AIR_VALUE_CONST_POISON:
      emit_record(&c->w, CST_POISON, &c->r);
      return;
   default:
      break;
   }

   switch (v->kind) {
   case AIR_VALUE_CONST_INT:
      push_signed(&c->r, (int64_t)air_const_int_value(v, true));
      emit_record(&c->w, CST_INTEGER, &c->r);
      break;
   case AIR_VALUE_CONST_FLOAT:
      push(&c->r, v->float_bits);
      emit_record(&c->w, CST_FLOAT, &c->r);
      break;
   case AIR_VALUE_CONST_VECTOR:
   case AIR_VALUE_CONST_AGGREGATE: {
      bool data = is_data_record(v);
      for (unsigned i = 0; i < v->aggregate.count; i++) {
         struct air_value *e = v->aggregate.elements[i];
         push(&c->r, data ? e->integer : value_id(c, e));
      }
      emit_record(&c->w, data ? CST_DATA : CST_AGGREGATE, &c->r);
      break;
   }
   case AIR_VALUE_CONST_CAST:
      push(&c->r, v->cast.op - AIR_OP_TRUNC);
      push(&c->r, type_id(v->cast.operand->type));
      push(&c->r, value_id(c, v->cast.operand));
      emit_record(&c->w, CST_CE_CAST, &c->r);
      break;
   default:
      fail(c, "a constant of kind %u", v->kind);
      break;
   }
}

static void
write_constants(struct ctx *c, struct util_dynarray *list)
{
   if (!list->size)
      return;
   enter_block(&c->w, BLOCK_CONSTANTS, 4);
   const struct air_type *last = NULL;
   util_dynarray_foreach(list, struct air_value *, p) {
      struct air_value *v = *p;
      if (v->type != last) {
         push(&c->r, type_id(v->type));
         emit_record(&c->w, CST_SETTYPE, &c->r);
         last = v->type;
      }
      write_constant(c, v);
   }
   exit_block(&c->w);
}

static void
write_metadata(struct ctx *c)
{
   if (!c->md_strings.size && !c->md_nodes.size && list_is_empty(&c->m->named_md))
      return;
   enter_block(&c->w, BLOCK_METADATA, 4);

   /* All strings in one record: [count, offset to the characters], and a
    * blob of their sizes as VBR6 and then the characters. */
   unsigned count = util_dynarray_num_elements(&c->md_strings, struct air_md *);
   if (count) {
      struct writer sizes = {0};
      util_dynarray_init(&sizes.bytes, c->mem);
      util_dynarray_foreach(&c->md_strings, struct air_md *, md)
         emit_vbr(&sizes, (*md)->string.size, 6);
      align32(&sizes);
      struct util_dynarray blob;
      util_dynarray_init(&blob, c->mem);
      util_dynarray_append_array(&blob, uint8_t, sizes.bytes.data,
                                 sizes.bytes.size);
      util_dynarray_foreach(&c->md_strings, struct air_md *, md)
         util_dynarray_append_array(&blob, char, (*md)->string.bytes,
                                    (*md)->string.size);

      struct abbrev a = {{{ABBREV_LITERAL, METADATA_STRINGS},
                          {ABBREV_VBR, 6},
                          {ABBREV_VBR, 6},
                          {ABBREV_BLOB, 0}},
                         4};
      unsigned id = define_abbrev(&c->w, &a);
      emit(&c->w, id, current(&c->w)->abbrev_width);
      emit_vbr(&c->w, count, 6);
      emit_vbr(&c->w, sizes.bytes.size, 6);
      emit_blob(&c->w, blob.data, blob.size);
   }

   util_dynarray_foreach(&c->md_nodes, struct air_md *, p) {
      struct air_md *md = *p;
      if (md->kind == AIR_MD_VALUE) {
         push(&c->r, type_id(md->value->type));
         push(&c->r, value_id(c, md->value));
         emit_record(&c->w, METADATA_VALUE, &c->r);
      } else {
         for (unsigned i = 0; i < md->node.count; i++) {
            struct air_md *op = md->node.operands[i];
            push(&c->r, op ? md_id(c, op) + 1 : 0);
         }
         emit_record(&c->w, METADATA_NODE, &c->r);
      }
   }

   list_for_each_entry(struct air_named_md, named, &c->m->named_md, link) {
      write_string_record(c, METADATA_NAME, named->name);
      for (unsigned i = 0; i < named->count; i++)
         push(&c->r, md_id(c, named->nodes[i]));
      emit_record(&c->w, METADATA_NAMED_NODE, &c->r);
   }
   exit_block(&c->w);
}

/* An operand relative to the instruction's number, with its type if it is
 * made later. */
static void
push_value_and_type(struct ctx *c, const struct air_value *v, unsigned id)
{
   unsigned vid = value_id(c, v);
   push(&c->r, (uint32_t)(id - vid));
   if (vid >= id)
      push(&c->r, type_id(v->type));
}

static void
push_value(struct ctx *c, const struct air_value *v, unsigned id)
{
   push(&c->r, (uint32_t)(id - value_id(c, v)));
}

/* LLVM's bitcode bits of the fast-math flags. */
static uint64_t
fast_math_bits(uint32_t flags)
{
   uint64_t bits = 0;
   if (flags & AIR_FAST_REASSOC)
      bits |= 1 << 7;
   if (flags & AIR_FAST_NNAN)
      bits |= 1 << 1;
   if (flags & AIR_FAST_NINF)
      bits |= 1 << 2;
   if (flags & AIR_FAST_NSZ)
      bits |= 1 << 3;
   if (flags & AIR_FAST_ARCP)
      bits |= 1 << 4;
   if (flags & AIR_FAST_CONTRACT)
      bits |= 1 << 5;
   if (flags & AIR_FAST_AFN)
      bits |= 1 << 6;
   return bits;
}

static unsigned
binop_code(enum air_op op)
{
   switch (op) {
   case AIR_OP_ADD:
   case AIR_OP_FADD:
      return 0;
   case AIR_OP_SUB:
   case AIR_OP_FSUB:
      return 1;
   case AIR_OP_MUL:
   case AIR_OP_FMUL:
      return 2;
   case AIR_OP_UDIV:
      return 3;
   case AIR_OP_SDIV:
   case AIR_OP_FDIV:
      return 4;
   case AIR_OP_UREM:
      return 5;
   case AIR_OP_SREM:
   case AIR_OP_FREM:
      return 6;
   case AIR_OP_SHL:
      return 7;
   case AIR_OP_LSHR:
      return 8;
   case AIR_OP_ASHR:
      return 9;
   case AIR_OP_AND:
      return 10;
   case AIR_OP_OR:
      return 11;
   default:
      return 12;
   }
}

static void
write_instr(struct ctx *c, struct air_value *v, unsigned id)
{
   struct air_instr *in = &v->instr;
   struct air_value **ops = in->operands;
   uint64_t fmf = fast_math_bits(in->fast_math);
   unsigned code;

   switch (in->op) {
   case AIR_OP_ADD ... AIR_OP_FREM:
      code = FUNC_INST_BINOP;
      push_value_and_type(c, ops[0], id);
      push_value(c, ops[1], id);
      push(&c->r, binop_code(in->op));
      if (in->op >= AIR_OP_FADD && fmf)
         push(&c->r, fmf);
      break;
   case AIR_OP_FNEG:
      code = FUNC_INST_UNOP;
      push_value_and_type(c, ops[0], id);
      push(&c->r, 0);
      if (fmf)
         push(&c->r, fmf);
      break;
   case AIR_OP_TRUNC ... AIR_OP_ADDRSPACECAST:
      code = FUNC_INST_CAST;
      push_value_and_type(c, ops[0], id);
      push(&c->r, type_id(v->type));
      push(&c->r, in->op - AIR_OP_TRUNC);
      break;
   case AIR_OP_ICMP:
   case AIR_OP_FCMP:
      code = FUNC_INST_CMP2;
      push_value_and_type(c, ops[0], id);
      push_value(c, ops[1], id);
      push(&c->r, in->predicate);
      if (in->op == AIR_OP_FCMP && fmf)
         push(&c->r, fmf);
      break;
   case AIR_OP_SELECT:
      code = FUNC_INST_VSELECT;
      push_value_and_type(c, ops[1], id);
      push_value(c, ops[2], id);
      push_value_and_type(c, ops[0], id);
      if (fmf && air_type_is_float(air_type_scalar(v->type)))
         push(&c->r, fmf);
      break;
   case AIR_OP_EXTRACTELEMENT:
      code = FUNC_INST_EXTRACTELT;
      push_value_and_type(c, ops[0], id);
      push_value_and_type(c, ops[1], id);
      break;
   case AIR_OP_INSERTELEMENT:
      code = FUNC_INST_INSERTELT;
      push_value_and_type(c, ops[0], id);
      push_value(c, ops[1], id);
      push_value_and_type(c, ops[2], id);
      break;
   case AIR_OP_SHUFFLEVECTOR:
      code = FUNC_INST_SHUFFLEVEC;
      push_value_and_type(c, ops[0], id);
      push_value(c, ops[1], id);
      push_value(c, ops[2], id);
      break;
   case AIR_OP_EXTRACTVALUE:
      code = FUNC_INST_EXTRACTVAL;
      push_value_and_type(c, ops[0], id);
      for (unsigned i = 0; i < in->num_indices; i++)
         push(&c->r, in->indices[i]);
      break;
   case AIR_OP_INSERTVALUE:
      code = FUNC_INST_INSERTVAL;
      push_value_and_type(c, ops[0], id);
      push_value_and_type(c, ops[1], id);
      for (unsigned i = 0; i < in->num_indices; i++)
         push(&c->r, in->indices[i]);
      break;
   case AIR_OP_ALLOCA: {
      /* The type held, the count's type, the count by its absolute number,
       * and a word of bits: the alignment's code in bits 0-4 and 8-10, and
       * bit 6 that says the type is given. Address space 0 is the default,
       * which needs no field. */
      code = FUNC_INST_ALLOCA;
      unsigned align = encoded_align(in->align);
      push(&c->r, type_id(in->source_type));
      push(&c->r, type_id(ops[0]->type));
      push(&c->r, value_id(c, ops[0]));
      push(&c->r, (align & 31) | 1u << 6 | (align >> 5) << 8);
      break;
   }
   case AIR_OP_LOAD:
      code = FUNC_INST_LOAD;
      push_value_and_type(c, ops[0], id);
      push(&c->r, type_id(v->type));
      push(&c->r, encoded_align(in->align));
      push(&c->r, in->is_volatile);
      break;
   case AIR_OP_STORE:
      code = FUNC_INST_STORE;
      push_value_and_type(c, ops[1], id);
      push_value_and_type(c, ops[0], id);
      push(&c->r, encoded_align(in->align));
      push(&c->r, in->is_volatile);
      break;
   case AIR_OP_GEP:
      code = FUNC_INST_GEP;
      push(&c->r, in->inbounds ? 1 : 0);
      push(&c->r, type_id(in->source_type));
      for (unsigned i = 0; i < in->num_operands; i++)
         push_value_and_type(c, ops[i], id);
      break;
   case AIR_OP_CALL: {
      code = FUNC_INST_CALL;
      push(&c->r, add_attrs(c, &in->attrs));
      /* The calling convention 0, an explicit type, and fast-math flags if
       * there are any. */
      push(&c->r, 1u << 15 | (fmf ? 1u << 17 : 0));
      if (fmf)
         push(&c->r, fmf);
      push(&c->r, type_id(in->source_type));
      push_value_and_type(c, ops[0], id);
      for (unsigned i = 1; i < in->num_operands; i++)
         push_value(c, ops[i], id);
      break;
   }
   case AIR_OP_PHI:
      code = FUNC_INST_PHI;
      push(&c->r, type_id(v->type));
      for (unsigned i = 0; i < in->num_operands; i++) {
         push_signed(&c->r, (int64_t)id - (int64_t)value_id(c, ops[i]));
         push(&c->r, in->blocks[i]->index);
      }
      if (fmf && air_type_is_float(air_type_scalar(v->type)))
         push(&c->r, fmf);
      break;
   case AIR_OP_BR:
      code = FUNC_INST_BR;
      push(&c->r, in->blocks[0]->index);
      break;
   case AIR_OP_CONDBR:
      code = FUNC_INST_BR;
      push(&c->r, in->blocks[0]->index);
      push(&c->r, in->blocks[1]->index);
      push_value(c, ops[0], id);
      break;
   case AIR_OP_RET:
      code = FUNC_INST_RET;
      if (in->num_operands)
         push_value_and_type(c, ops[0], id);
      break;
   case AIR_OP_UNREACHABLE:
      code = FUNC_INST_UNREACHABLE;
      break;
   default:
      fail(c, "an instruction %u", in->op);
      return;
   }
   emit_record(&c->w, code, &c->r);
}

static void
write_function(struct ctx *c, struct air_function *f, unsigned num_module_values)
{
   /* Arguments, then the function's constants, then its instructions. */
   unsigned id = num_module_values;
   for (unsigned i = 0; i < f->num_args; i++)
      f->args[i]->index = id++;

   c->function_ids = _mesa_hash_table_create(c->mem, const_hash, const_equal);
   util_dynarray_init(&c->function_constants, c->mem);
   unsigned num_blocks = 0;
   air_foreach_block(block, f) {
      block->index = num_blocks++;
      air_foreach_instr(v, block) {
         for (unsigned i = 0; i < v->instr.num_operands; i++)
            add_constant(c, v->instr.operands[i], c->function_ids,
                         &c->function_constants);
      }
   }
   number_constants(c, &c->function_constants, c->function_ids, id);
   id += util_dynarray_num_elements(&c->function_constants, struct air_value *);

   unsigned first_instr = id;
   air_foreach_block(block, f) {
      air_foreach_instr(v, block) {
         if (v->type->kind != AIR_TYPE_VOID)
            v->index = id++;
      }
   }

   assert(bit_position(&c->w) % 32 == 0);
   _mesa_hash_table_insert(c->function_offsets, f,
                           (void *)(uintptr_t)(bit_position(&c->w) / 32));

   enter_block(&c->w, BLOCK_FUNCTION, 4);
   push(&c->r, num_blocks);
   emit_record(&c->w, FUNC_DECLAREBLOCKS, &c->r);
   write_constants(c, &c->function_constants);

   id = first_instr;
   air_foreach_block(block, f) {
      air_foreach_instr(v, block) {
         write_instr(c, v, id);
         if (v->type->kind != AIR_TYPE_VOID)
            id++;
      }
   }
   exit_block(&c->w);

   _mesa_hash_table_destroy(c->function_ids, NULL);
   c->function_ids = NULL;
}

/* The module's symbol table: where each function's block starts, in words.
 * LLVM counts from one word before the identification block, which is the
 * magic at the bitcode's start, where bit_position() counts from. */
static void
write_module_vst(struct ctx *c, uint64_t offset_at)
{
   assert(bit_position(&c->w) % 32 == 0);
   backpatch(&c->w, offset_at, bit_position(&c->w) / 32, 32);

   enter_block(&c->w, BLOCK_VALUE_SYMTAB, 4);
   list_for_each_entry(struct air_function, f, &c->m->functions, link) {
      if (air_function_is_declaration(f))
         continue;
      struct hash_entry *entry = _mesa_hash_table_search(c->function_offsets, f);
      push(&c->r, f->value.index);
      push(&c->r, (uintptr_t)entry->data);
      emit_record(&c->w, VST_FNENTRY, &c->r);
   }
   exit_block(&c->w);
}

static void
write_strtab(struct ctx *c)
{
   enter_block(&c->w, BLOCK_STRTAB, 3);
   struct abbrev a = {{{ABBREV_LITERAL, STRTAB_BLOB}, {ABBREV_BLOB, 0}}, 2};
   unsigned id = define_abbrev(&c->w, &a);
   emit(&c->w, id, current(&c->w)->abbrev_width);
   emit_blob(&c->w, c->strtab.data, c->strtab.size);
   exit_block(&c->w);
}

static void
put32(uint8_t *at, uint32_t value)
{
   at[0] = value;
   at[1] = value >> 8;
   at[2] = value >> 16;
   at[3] = value >> 24;
}

bool
air_write_bitcode(const struct air_module *m, void **data, size_t *size,
                  char **error)
{
   struct ctx c = {.m = m};
   c.mem = ralloc_context(NULL);
   *data = NULL;
   *size = 0;
   *error = NULL;

   if (!air_module_check(m, error)) {
      ralloc_free(c.mem);
      return false;
   }
   /* A module of typed pointers is written only whole: Metal's reader takes
    * one with an opaque pointer anywhere as a module of opaque pointers, and
    * one whose pointers are not consistent it may not take at all. */
   if (air_module_has_typed_pointers(m) && !air_module_check_typed(m, error)) {
      ralloc_free(c.mem);
      return false;
   }

   util_dynarray_init(&c.w.bytes, NULL);
   util_dynarray_init(&c.module_constants, c.mem);
   util_dynarray_init(&c.md_strings, c.mem);
   util_dynarray_init(&c.md_nodes, c.mem);
   util_dynarray_init(&c.groups, c.mem);
   util_dynarray_init(&c.lists, c.mem);
   util_dynarray_init(&c.strtab, c.mem);
   c.module_ids = _mesa_hash_table_create(c.mem, const_hash, const_equal);
   c.md_ids = _mesa_hash_table_create(c.mem, _mesa_hash_pointer,
                                      _mesa_key_pointer_equal);
   c.function_offsets = _mesa_hash_table_create(c.mem, _mesa_hash_pointer,
                                                _mesa_key_pointer_equal);

   /* The wrapper's header, filled in at the end. */
   memset(util_dynarray_grow_bytes(&c.w.bytes, 1, 20), 0, 20);
   c.w.start = 20;

   /* Global values first, then the module's constants. */
   unsigned id = 0;
   list_for_each_entry(struct air_global, g, &m->globals, link)
      g->value.index = id++;
   list_for_each_entry(struct air_function, f, &m->functions, link)
      f->value.index = id++;
   c.num_globals = id;
   list_for_each_entry(struct air_global, g, &m->globals, link) {
      if (g->initializer)
         add_constant(&c, g->initializer, c.module_ids, &c.module_constants);
   }
   list_for_each_entry(struct air_named_md, named, &m->named_md, link) {
      for (unsigned i = 0; i < named->count; i++)
         add_md(&c, named->nodes[i]);
   }
   number_constants(&c, &c.module_constants, c.module_ids, id);
   id += util_dynarray_num_elements(&c.module_constants, struct air_value *);
   number_md(&c);

   /* Attributes are numbered as the functions are written, before their
    * blocks: so the function records and the calls are gone over first. */
   list_for_each_entry(struct air_function, f, &m->functions, link) {
      add_attrs(&c, &f->attrs);
      air_foreach_block(block, f) {
         air_foreach_instr(v, block) {
            if (v->instr.op == AIR_OP_CALL)
               add_attrs(&c, &v->instr.attrs);
         }
      }
   }

   /* The magic, "BC" 0xC0DE. */
   emit(&c.w, 'B', 8);
   emit(&c.w, 'C', 8);
   emit(&c.w, 0x0, 4);
   emit(&c.w, 0xC, 4);
   emit(&c.w, 0xE, 4);
   emit(&c.w, 0xD, 4);

   write_identification(&c);

   enter_block(&c.w, BLOCK_MODULE, 3);
   push(&c.r, 2);
   emit_record(&c.w, MODULE_VERSION, &c.r);
   write_types(&c);
   write_attributes(&c);
   uint64_t vst_offset_at = write_module_info(&c);
   write_constants(&c, &c.module_constants);
   write_metadata(&c);
   list_for_each_entry(struct air_function, f, &m->functions, link) {
      if (!air_function_is_declaration(f))
         write_function(&c, f, id);
   }
   write_module_vst(&c, vst_offset_at);
   exit_block(&c.w);

   write_strtab(&c);

   /* The wrapper: magic, version, offset and size of the bitcode, and the
    * CPU type, which LLVM leaves at ~0 for a target it has no number for;
    * then the file is padded to 16 bytes. */
   assert(c.w.acc_bits == 0);
   uint8_t *bytes = c.w.bytes.data;
   put32(bytes + 0, 0x0B17C0DE);
   put32(bytes + 4, 0);
   put32(bytes + 8, 20);
   put32(bytes + 12, c.w.bytes.size - 20);
   put32(bytes + 16, ~0u);
   while (c.w.bytes.size % 16)
      util_dynarray_append_typed(&c.w.bytes, uint8_t, 0);

   free(c.r.values);
   if (c.error) {
      *error = c.error;
      util_dynarray_fini(&c.w.bytes);
      ralloc_free(c.mem);
      return false;
   }
   *size = c.w.bytes.size;
   *data = malloc(*size);
   memcpy(*data, c.w.bytes.data, *size);
   util_dynarray_fini(&c.w.bytes);
   ralloc_free(c.mem);
   return true;
}
