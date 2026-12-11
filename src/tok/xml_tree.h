// homr C++ 移植：xml.etree.ElementTree 的最小子集（music_xml_generator 用到的部分）。
// 序列化格式與 Python ElementTree.write(encoding="unicode", xml_declaration=True) 完全一致：
// 屬性依插入順序、無子元素且無文字時寫成 "<tag />"、文字跳脫 & < >、屬性另跳脫 " \r \n \t、
// 註解寫成 "<!--text-->"（不跳脫）。
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace homr {

struct XmlElement;
using XmlPtr = std::shared_ptr<XmlElement>;
using XmlAttrib = std::vector<std::pair<std::string, std::string>>;

struct XmlElement {
  std::string tag;
  bool is_comment = false;
  XmlAttrib attrib;                 // 依插入順序
  std::optional<std::string> text;  // None 與 "" 都視為無文字（Python: if text）
  std::optional<std::string> tail;
  std::vector<XmlPtr> children;

  // Element.get(key, default)
  std::optional<std::string> get(const std::string& key) const;
  std::string get(const std::string& key, const std::string& def) const;
  void set(const std::string& key, const std::string& value);
  void pop_attrib(const std::string& key);
  void append(const XmlPtr& child) { children.push_back(child); }
  void insert(size_t index, const XmlPtr& child);
  void remove(const XmlPtr& child);  // 以指標身分比較（Python list.remove + Element 無 __eq__）
  long index_of(const XmlPtr& child) const;  // list(elem).index(child)，找不到回傳 -1

  // find("tag") 或 find("a/b")：第一個符合的子孫（ElementPath 的簡單路徑）
  XmlPtr find(const std::string& path) const;
  std::vector<XmlPtr> findall(const std::string& tag) const;  // 直接子元素
  // findtext(tag, default)：找到時回傳 text（None 則 ""），找不到回傳 default
  std::string findtext(const std::string& tag, const std::string& def = "") const;
  size_t size() const { return children.size(); }
};

XmlPtr make_element(const std::string& tag, const XmlAttrib& attrib = {});
XmlPtr sub_element(const XmlPtr& parent, const std::string& tag, const XmlAttrib& attrib = {});
XmlPtr make_comment(const std::string& text);
// Element.iter(tag)：深度優先（含自己）
std::vector<XmlPtr> xml_iter(const XmlPtr& element, const std::string& tag);

// ET.tostring(element, encoding="unicode")
std::string xml_to_string(const XmlPtr& element);
// ET.ElementTree(element).write(f, encoding="unicode", xml_declaration=True) 寫出的完整內容
std::string xml_document_string(const XmlPtr& root);

}  // namespace homr
