import MapExplorer from "@/components/map/MapExplorer";
import { places } from "@/data/places";

export default function Home() {
  return <MapExplorer places={places} />;
}
