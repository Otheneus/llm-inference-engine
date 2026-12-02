// lie-tokenize: one JSON-escaped-free text per line on stdin -> ids per line.
//   lie-tokenize <tokenizer.json> [--no-bos] [--decode]
// With --decode, reads space-separated ids and prints the text.
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>

#include "json.h"
#include "tokenizer.h"

using namespace lie;

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s <tokenizer.json> [--no-bos] [--decode]\n", argv[0]);
    return 1;
  }
  bool bos = true, decode = false;
  for (int i = 2; i < argc; ++i) {
    if (!strcmp(argv[i], "--no-bos")) bos = false;
    if (!strcmp(argv[i], "--decode")) decode = true;
  }
  Tokenizer tok(argv[1]);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (decode) {
      std::istringstream ss(line);
      std::vector<int> ids;
      int x;
      while (ss >> x) ids.push_back(x);
      printf("%s\n", json_quote(tok.decode(ids)).c_str());
    } else {
      // input lines are JSON strings so newlines etc. survive
      std::string text = Json::parse(line).str();
      auto ids = tok.encode(text, bos);
      for (size_t i = 0; i < ids.size(); ++i) printf(i ? " %d" : "%d", ids[i]);
      printf("\n");
    }
  }
  return 0;
}
