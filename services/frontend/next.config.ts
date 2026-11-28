import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  basePath: "/diflector/tradeai",
  allowedDevOrigins: ["necrolich.ru", "192.168.1.92", "localhost", "127.0.0.1"],
};

export default nextConfig;
