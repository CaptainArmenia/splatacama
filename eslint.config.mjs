import { dirname } from "path";
import { fileURLToPath } from "url";
import { FlatCompat } from "@eslint/eslintrc";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

const compat = new FlatCompat({
  baseDirectory: __dirname,
});

const eslintConfig = [
  // pipeline/: the scripts that build the scenes, copies of files that live elsewhere
  { ignores: [".next/**", "next-env.d.ts", "pipeline/**"] },
  ...compat.extends("next/core-web-vitals", "next/typescript"),
  {
    rules: {
      // The splat viewer's objects are typed `any` in places, on purpose (see CLAUDE.md)
      "@typescript-eslint/no-explicit-any": "off",
      // Preview images come straight from the R2 bucket; next/image's optimizer isn't set up for it
      "@next/next/no-img-element": "off",
    },
  },
  {
    // CommonJS config file
    files: ["next.config.js"],
    rules: { "@typescript-eslint/no-require-imports": "off" },
  },
];

export default eslintConfig;
