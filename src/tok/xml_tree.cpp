// homr C++ 移植：xml.etree.ElementTree 最小子集
#include "tok/xml_tree.h"

#include <algorithm>
#include <stdexcept>

namespace homr {

std::optional<std::string> XmlElement::get(const std::string& key) const {
  for (const auto& [k, v] : attrib)
    if (k == key) return v;
  return std::nullopt;
}

std::string XmlElement::get(const std::string& key, const std::string& def) const {
  auto v = get(key);
  return v ? *v : def;
}

void XmlElement::set(const std::string& key, const std::string& value) {
  for (auto& [k, v] : attrib)
    if (k == key) {
      v = value;
      return;
    }
  attrib.emplace_back(key, value);
}

void XmlElement::pop_attrib(const std::string& key) {
  attrib.erase(std::remove_if(attrib.begin(), attrib.end(), [&](const auto& kv) { return kv.first == key; }),
               attrib.end());
}

void XmlElement::insert(size_t index, const XmlPtr& child) {
  if (index > children.size()) index = children.size();
  children.insert(children.begin() + static_cast<long>(index), child);
}

void XmlElement::remove(const XmlPtr& child) {
  auto it = std::find(children.begin(), children.end(), child);
  if (it == children.end()) throw std::invalid_argument("list.remove(x): x not in list");
  children.erase(it);
}

long XmlElement::index_of(const XmlPtr& child) const {
  auto it = std::find(children.begin(), children.end(), child);
  return it == children.end() ? -1 : static_cast<long>(it - children.begin());
}

XmlPtr XmlElement::find(const std::string& path) const {
  auto slash = path.find('/');
  if (slash == std::string::npos) {
    for (const auto& c : children)
      if (!c->is_comment && c->tag == path) return c;
    return nullptr;
  }
  std::string head = path.substr(0, slash), rest = path.substr(slash + 1);
  for (const auto& c : children)
    if (!c->is_comment && c->tag == head)
      if (auto r = c->find(rest)) return r;
  return nullptr;
}

std::vector<XmlPtr> XmlElement::findall(const std::string& tag) const {
  std::vector<XmlPtr> r;
  for (const auto& c : children)
    if (!c->is_comment && c->tag == tag) r.push_back(c);
  return r;
}

std::string XmlElement::findtext(const std::string& tag, const std::string& def) const {
  auto e = find(tag);
  if (!e) return def;
  return e->text.value_or("");
}

namespace {
void iter_impl(const XmlPtr& e, const std::string& tag, std::vector<XmlPtr>& out) {
  if (!e->is_comment && e->tag == tag) out.push_back(e);
  for (const auto& c : e->children) iter_impl(c, tag, out);
}

std::string escape_cdata(const std::string& s) {
  std::string r;
  r.reserve(s.size());
  for (char c : s) {
    switch (c) {
      case '&': r += "&amp;"; break;
      case '<': r += "&lt;"; break;
      case '>': r += "&gt;"; break;
      default: r += c;
    }
  }
  return r;
}

std::string escape_attrib(const std::string& s) {
  std::string r;
  r.reserve(s.size());
  for (char c : s) {
    switch (c) {
      case '&': r += "&amp;"; break;
      case '<': r += "&lt;"; break;
      case '>': r += "&gt;"; break;
      case '"': r += "&quot;"; break;
      case '\r': r += "&#13;"; break;
      case '\n': r += "&#10;"; break;
      case '\t': r += "&#09;"; break;
      default: r += c;
    }
  }
  return r;
}

void serialize(const XmlElement& e, std::string& out) {
  if (e.is_comment) {
    out += "<!--";
    out += e.text.value_or("");
    out += "-->";
  } else {
    out += "<" + e.tag;
    for (const auto& [k, v] : e.attrib) out += " " + k + "=\"" + escape_attrib(v) + "\"";
    bool has_text = e.text && !e.text->empty();
    if (has_text || !e.children.empty()) {
      out += ">";
      if (has_text) out += escape_cdata(*e.text);
      for (const auto& c : e.children) serialize(*c, out);
      out += "</" + e.tag + ">";
    } else {
      out += " />";
    }
  }
  if (e.tail && !e.tail->empty()) out += escape_cdata(*e.tail);
}
}  // namespace

std::vector<XmlPtr> xml_iter(const XmlPtr& element, const std::string& tag) {
  std::vector<XmlPtr> out;
  iter_impl(element, tag, out);
  return out;
}

XmlPtr make_element(const std::string& tag, const XmlAttrib& attrib) {
  auto e = std::make_shared<XmlElement>();
  e->tag = tag;
  e->attrib = attrib;
  return e;
}

XmlPtr sub_element(const XmlPtr& parent, const std::string& tag, const XmlAttrib& attrib) {
  auto e = make_element(tag, attrib);
  parent->append(e);
  return e;
}

XmlPtr make_comment(const std::string& text) {
  auto e = std::make_shared<XmlElement>();
  e->is_comment = true;
  e->text = text;
  return e;
}

std::string xml_to_string(const XmlPtr& element) {
  std::string out;
  serialize(*element, out);
  return out;
}

std::string xml_document_string(const XmlPtr& root) {
  // Python 3.12：encoding="unicode" 時宣告行的編碼取 locale.getencoding()（macOS／iOS 為 utf-8）
  return "<?xml version='1.0' encoding='utf-8'?>\n" + xml_to_string(root);
}

}  // namespace homr
