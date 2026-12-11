#include "geom/geom_json.h"

namespace homr {

using nlohmann::json;

json box_json(const AngledBoundingBox& b) {
  return json{{"kind", b.is_ellipse() ? "BoundingEllipse" : "RotatedBoundingBox"},
              {"center", {b.center.x, b.center.y}},
              {"size", {b.size.x, b.size.y}},
              {"angle", b.angle}};
}

json box_json(const BoundingBox& b) {
  return json{{"kind", "BoundingBox"}, {"box", {b.box[0], b.box[1], b.box[2], b.box[3]}}};
}

json symbol_json(const SymbolOnStaff& s) {
  json d{{"type", s.type_name()}, {"center", {s.center.x, s.center.y}}};
  switch (s.kind()) {
    case SymbolKind::Note: {
      const auto& n = static_cast<const Note&>(s);
      d["position"] = n.position;
      d["has_dot"] = n.has_dot;
      d["stem_direction"] = n.stem_direction.has_value() ? json(stem_direction_name(*n.stem_direction)) : json(nullptr);
      d["box"] = box_json(n.box);
      break;
    }
    case SymbolKind::Accidental: {
      const auto& a = static_cast<const Accidental&>(s);
      d["position"] = a.position;
      d["box"] = box_json(a.box);
      break;
    }
    case SymbolKind::Rest:
      d["box"] = box_json(static_cast<const Rest&>(s).box);
      break;
    case SymbolKind::Clef:
      d["box"] = box_json(static_cast<const Clef&>(s).box);
      break;
    case SymbolKind::BarLine:
      d["box"] = box_json(static_cast<const BarLine&>(s).box);
      break;
  }
  return d;
}

json staff_json(const Staff& st) {
  json grid = json::array();
  for (const auto& p : st.grid) {
    grid.push_back(json{{"x", p.x}, {"y", p.y}, {"angle", p.angle}});
  }
  json symbols = json::array();
  for (const auto& s : st.symbols) symbols.push_back(symbol_json(*s));
  return json{{"min_x", st.min_x},
              {"max_x", st.max_x},
              {"min_y", st.min_y},
              {"max_y", st.max_y},
              {"average_unit_size", st.average_unit_size},
              {"is_grandstaff", st.is_grandstaff},
              {"grid", grid},
              {"symbols", symbols}};
}

json multistaff_json(const std::vector<MultiStaff>& ms) {
  json r = json::array();
  for (const auto& m : ms) {
    json staffs = json::array();
    for (const auto& s : m.staffs) staffs.push_back(staff_json(*s));
    json conns = json::array();
    for (const auto& c : m.connections) conns.push_back(box_json(c));
    r.push_back(json{{"staffs", staffs}, {"connections", conns}, {"certain", m.certain}});
  }
  return r;
}

}  // namespace homr
