"use client";

import * as React from "react";
import * as THREE from "three";
import { Canvas, useFrame } from "@react-three/fiber";
import { Edges, Float, Sparkles } from "@react-three/drei";
import {
  Bloom,
  ChromaticAberration,
  EffectComposer,
} from "@react-three/postprocessing";
import { ShieldOrbFallback } from "@/components/3d/ShieldOrbFallback";
import { cn } from "@/lib/utils";
import type { ShieldAuraState } from "@/types/chat";

export interface AgentShieldCanvasProps {
  state?: ShieldAuraState;
  boost?: boolean;
  variant?: "hero" | "compact";
  className?: string;
}

interface AuraPaletteConfig {
  primary: THREE.Color;
  secondary: THREE.Color;
  rim: THREE.Color;
  speed: number;
  distort: number;
  shieldRadius: number;
  orbitSpeed: number;
}

const AURA_PALETTES: Record<ShieldAuraState, AuraPaletteConfig> = {
  idle: {
    primary: new THREE.Color("#D82D8B"),
    secondary: new THREE.Color("#A50064"),
    rim: new THREE.Color("#FCE7F3"),
    speed: 1.0,
    distort: 0.14,
    shieldRadius: 1.48,
    orbitSpeed: 0.42,
  },
  scanning: {
    primary: new THREE.Color("#C026D3"),
    secondary: new THREE.Color("#D82D8B"),
    rim: new THREE.Color("#FAE8FF"),
    speed: 2.35,
    distort: 0.24,
    shieldRadius: 1.62,
    orbitSpeed: 1.35,
  },
  verified: {
    primary: new THREE.Color("#10B981"),
    secondary: new THREE.Color("#D82D8B"),
    rim: new THREE.Color("#D1FAE5"),
    speed: 1.55,
    distort: 0.11,
    shieldRadius: 1.34,
    orbitSpeed: 0.78,
  },
  alert: {
    primary: new THREE.Color("#F59E0B"),
    secondary: new THREE.Color("#EF4444"),
    rim: new THREE.Color("#FEF3C7"),
    speed: 2.8,
    distort: 0.28,
    shieldRadius: 1.56,
    orbitSpeed: 1.5,
  },
};

const BUBBLE_VERTEX_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uDistort;
  uniform float uSpeed;

  varying vec3 vNormalWorld;
  varying vec3 vViewPosition;
  varying vec3 vLocalPos;
  varying float vWave;

  void main() {
    float t = uTime * uSpeed;
    float waveA = sin(position.x * 3.1 + t * 1.4) * cos(position.y * 2.9 - t * 1.1);
    float waveB = sin(position.z * 3.6 - t * 1.3) * cos(position.x * 2.3 + t * 0.9);
    float displacement = (waveA * 0.6 + waveB * 0.4) * uDistort;

    vec3 displaced = position + normal * displacement;
    vLocalPos = displaced;
    vWave = waveA * 0.5 + 0.5;

    vec4 worldPosition = modelMatrix * vec4(displaced, 1.0);
    vec4 mvPosition = viewMatrix * worldPosition;
    vViewPosition = -mvPosition.xyz;
    vNormalWorld = normalize(normalMatrix * normal);

    gl_Position = projectionMatrix * mvPosition;
  }
`;

const BUBBLE_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uBoost;
  uniform vec3 uColorPrimary;
  uniform vec3 uColorSecondary;
  uniform vec3 uColorRim;

  varying vec3 vNormalWorld;
  varying vec3 vViewPosition;
  varying vec3 vLocalPos;
  varying float vWave;

  // Thin-film iridescent palette matching liquid soap-bubble refraction
  vec3 thinFilmSpectrum(float angle, float timeShift) {
    vec3 a = vec3(0.55, 0.58, 0.68);
    vec3 b = vec3(0.45, 0.42, 0.35);
    vec3 c = vec3(1.0, 1.0, 1.0);
    vec3 d = vec3(0.05, 0.33, 0.67);
    float phase = angle * 1.65 + timeShift;
    return a + b * cos(6.28318 * (c * phase + d));
  }

  void main() {
    vec3 N = normalize(vNormalWorld);
    vec3 V = normalize(vViewPosition);
    float ndotv = clamp(dot(N, V), 0.0, 1.0);

    // Fresnel refraction rim
    float fresnel = pow(1.0 - ndotv, 2.45);
    float innerCore = pow(ndotv, 1.8);

    // Top-left Bubblephism key specular light + secondary fill
    vec3 keyLight = normalize(vec3(-0.65, 0.78, 0.62));
    vec3 fillLight = normalize(vec3(0.7, -0.4, 0.45));
    vec3 halfKey = normalize(keyLight + V);
    vec3 halfFill = normalize(fillLight + V);

    float specPrimary = pow(max(dot(N, halfKey), 0.0), 48.0);
    float specSoft = pow(max(dot(N, halfFill), 0.0), 16.0);

    float filmPhase = vWave * 0.45 + vLocalPos.y * 0.35 + uTime * 0.14;
    vec3 iridescence = thinFilmSpectrum(1.0 - ndotv, filmPhase);

    vec3 bodyColor = mix(uColorSecondary, uColorPrimary, clamp(vLocalPos.y * 0.55 + 0.5, 0.0, 1.0));
    vec3 refracted = mix(bodyColor * 0.72, iridescence, 0.42 + fresnel * 0.45);

    vec3 color = refracted * (0.48 + 0.52 * innerCore);
    color += uColorRim * fresnel * (0.95 + uBoost * 0.45);
    color += vec3(1.0) * specPrimary * 1.15;
    color += uColorPrimary * specSoft * 0.42;

    float alpha = clamp(0.42 + fresnel * 0.56 + specPrimary * 0.35, 0.42, 0.96);
    gl_FragColor = vec4(color, alpha);
  }
`;

interface ShieldPlateItem {
  angle: number;
  yOffset: number;
  tilt: number;
}

const SHIELD_PLATES: ShieldPlateItem[] = Array.from({ length: 6 }, (_, idx) => ({
  angle: (idx / 6) * Math.PI * 2,
  yOffset: idx % 2 === 0 ? 0.18 : -0.18,
  tilt: idx % 2 === 0 ? 0.22 : -0.22,
}));

interface SceneRigProps {
  state: ShieldAuraState;
  boost: boolean;
  variant: "hero" | "compact";
  pointerRef: React.MutableRefObject<{ x: number; y: number }>;
}

function AgentShieldSceneRig({
  state,
  boost,
  variant,
  pointerRef,
}: SceneRigProps) {
  const rootRef = React.useRef<THREE.Group>(null);
  const armorGroupRef = React.useRef<THREE.Group>(null);
  const ringOneRef = React.useRef<THREE.Mesh>(null);
  const ringTwoRef = React.useRef<THREE.Mesh>(null);
  const innerCoreRef = React.useRef<THREE.Mesh>(null);
  const bubbleMatRef = React.useRef<THREE.ShaderMaterial>(null);
  const plateRefs = React.useRef<(THREE.Group | null)[]>([]);
  const plateMatRefs = React.useRef<(THREE.MeshPhysicalMaterial | null)[]>([]);
  const ringOneMatRef = React.useRef<THREE.MeshBasicMaterial>(null);
  const ringTwoMatRef = React.useRef<THREE.MeshBasicMaterial>(null);
  const coreMatRef = React.useRef<THREE.MeshStandardMaterial>(null);
  const pointLightRef = React.useRef<THREE.PointLight>(null);

  const shaderArgs = React.useMemo(
    () => ({
      vertexShader: BUBBLE_VERTEX_SHADER,
      fragmentShader: BUBBLE_FRAGMENT_SHADER,
      uniforms: {
        uTime: { value: 0 },
        uDistort: { value: 0.14 },
        uSpeed: { value: 1.0 },
        uBoost: { value: 0.0 },
        uColorPrimary: { value: new THREE.Color("#D82D8B") },
        uColorSecondary: { value: new THREE.Color("#A50064") },
        uColorRim: { value: new THREE.Color("#FCE7F3") },
      },
      transparent: true,
      depthWrite: false,
    }),
    []
  );

  const currentRadius = React.useRef(1.48);
  const currentBoost = React.useRef(0);

  useFrame((clockState, delta) => {
    const dt = Math.min(delta, 0.05);
    const t = clockState.clock.getElapsedTime();
    const targetPalette = AURA_PALETTES[state];
    const boostFactor = boost ? 1 : 0;

    // Smooth color & physics interpolation across Shield Aura states
    const colorLerp = 1 - Math.exp(-dt * 5.2);
    const bubbleMat = bubbleMatRef.current;
    if (bubbleMat) {
      const u = bubbleMat.uniforms;
      (u.uColorPrimary.value as THREE.Color).lerp(
        boost && state === "idle"
          ? AURA_PALETTES.verified.primary
          : targetPalette.primary,
        colorLerp
      );
      (u.uColorSecondary.value as THREE.Color).lerp(
        targetPalette.secondary,
        colorLerp
      );
      (u.uColorRim.value as THREE.Color).lerp(targetPalette.rim, colorLerp);

      u.uTime.value = t;
      const targetDistort = targetPalette.distort + (boost ? 0.08 : 0);
      const targetSpeed = targetPalette.speed + (boost ? 1.15 : 0);
      u.uDistort.value = THREE.MathUtils.lerp(
        u.uDistort.value as number,
        targetDistort,
        colorLerp
      );
      u.uSpeed.value = THREE.MathUtils.lerp(
        u.uSpeed.value as number,
        targetSpeed,
        colorLerp
      );
      currentBoost.current = THREE.MathUtils.lerp(
        currentBoost.current,
        boostFactor,
        colorLerp
      );
      u.uBoost.value = currentBoost.current;
    }

    const activePrimary =
      (bubbleMat?.uniforms.uColorPrimary.value as THREE.Color | undefined) ??
      targetPalette.primary;
    const activeSecondary =
      (bubbleMat?.uniforms.uColorSecondary.value as THREE.Color | undefined) ??
      targetPalette.secondary;

    // Cursor parallax on the entire 3D assembly
    if (rootRef.current) {
      const targetRotY = pointerRef.current.x * 0.45;
      const targetRotX = -pointerRef.current.y * 0.35;
      rootRef.current.rotation.y = THREE.MathUtils.lerp(
        rootRef.current.rotation.y,
        targetRotY,
        1 - Math.exp(-dt * 6)
      );
      rootRef.current.rotation.x = THREE.MathUtils.lerp(
        rootRef.current.rotation.x,
        targetRotX,
        1 - Math.exp(-dt * 6)
      );

      const targetScale =
        (variant === "compact" ? 1.02 : 1.0) *
        (1 + currentBoost.current * 0.065);
      rootRef.current.scale.setScalar(
        THREE.MathUtils.lerp(rootRef.current.scale.x, targetScale, colorLerp)
      );
    }

    // Orbiting hexagonal armor plates
    const targetRadius = boost ? 1.32 : targetPalette.shieldRadius;
    currentRadius.current = THREE.MathUtils.lerp(
      currentRadius.current,
      targetRadius,
      colorLerp
    );
    const orbitSpeed = targetPalette.orbitSpeed + currentBoost.current * 1.1;

    if (armorGroupRef.current) {
      armorGroupRef.current.rotation.y += dt * orbitSpeed;
      armorGroupRef.current.rotation.z = Math.sin(t * 0.6) * 0.08;
    }

    SHIELD_PLATES.forEach((plate, idx) => {
      const grp = plateRefs.current[idx];
      if (!grp) return;
      const pulse =
        state === "alert"
          ? Math.sin(t * 14 + idx) * 0.045
          : Math.sin(t * 2.2 + idx * 1.1) * 0.035;
      const r = currentRadius.current + pulse;
      grp.position.set(
        Math.cos(plate.angle) * r,
        plate.yOffset + Math.sin(t * 1.6 + idx) * 0.05,
        Math.sin(plate.angle) * r
      );
      grp.lookAt(0, 0, 0);
      grp.rotateX(Math.PI / 2);
      grp.rotateZ(plate.tilt + Math.sin(t + idx) * 0.08);
    });

    plateMatRefs.current.forEach((mat) => {
      if (!mat) return;
      mat.color.copy(activePrimary);
      mat.emissive.copy(activePrimary);
      mat.emissiveIntensity = 0.35 + currentBoost.current * 0.5;
    });

    // Dual gyroscopic shield rings
    if (ringOneRef.current) {
      ringOneRef.current.rotation.z += dt * (orbitSpeed * 0.9);
      ringOneRef.current.rotation.x = 1.08 + Math.sin(t * 0.8) * 0.14;
    }
    if (ringTwoRef.current) {
      ringTwoRef.current.rotation.z -= dt * (orbitSpeed * 1.15);
      ringTwoRef.current.rotation.y = 0.85 + Math.cos(t * 0.7) * 0.16;
    }

    if (ringOneMatRef.current) {
      ringOneMatRef.current.color.copy(activePrimary);
    }
    if (ringTwoMatRef.current) {
      ringTwoMatRef.current.color.copy(activeSecondary);
    }

    if (innerCoreRef.current) {
      innerCoreRef.current.rotation.y -= dt * (0.9 + currentBoost.current * 1.4);
      innerCoreRef.current.rotation.x += dt * 0.55;
      const corePulse = 1 + Math.sin(t * (boost ? 6 : 2.5)) * 0.06;
      innerCoreRef.current.scale.setScalar(corePulse);
    }

    if (coreMatRef.current) {
      coreMatRef.current.color.copy(activePrimary);
      coreMatRef.current.emissive.copy(activePrimary);
      coreMatRef.current.emissiveIntensity = 1.3 + currentBoost.current * 0.9;
    }

    if (pointLightRef.current) {
      pointLightRef.current.color.copy(activePrimary);
      pointLightRef.current.intensity = 2.6 + currentBoost.current * 1.8;
    }
  });

  const activeHexEdgeColor =
    state === "alert"
      ? "#FBBF24"
      : state === "verified" || boost
        ? "#34D399"
        : state === "scanning"
          ? "#E879F9"
          : "#F9A8D4";

  return (
    <>
      <ambientLight intensity={0.45} />
      <directionalLight position={[-3.5, 4.2, 4.5]} intensity={1.9} color="#FCE7F3" />
      <directionalLight position={[3.2, -2.5, 2.5]} intensity={0.95} color="#D82D8B" />
      <pointLight ref={pointLightRef} position={[0, 0, 2.1]} intensity={2.6} distance={8} />

      <group ref={rootRef}>
        <Float
          speed={variant === "compact" ? 1.8 : 2.4}
          rotationIntensity={0.22}
          floatIntensity={variant === "compact" ? 0.16 : 0.35}
        >
          {/* Inner glowing cryptographic core */}
          <mesh ref={innerCoreRef}>
            <icosahedronGeometry args={[0.48, 1]} />
            <meshStandardMaterial
              ref={coreMatRef}
              color="#D82D8B"
              emissive="#D82D8B"
              emissiveIntensity={1.35}
              wireframe
              transparent
              opacity={0.78}
            />
          </mesh>

          {/* Liquid-bubble refracting core */}
          <mesh>
            <sphereGeometry args={[0.96, 64, 64]} />
            <shaderMaterial ref={bubbleMatRef} args={[shaderArgs]} />
          </mesh>

          {/* Orbiting hexagonal armored shield plates */}
          <group ref={armorGroupRef}>
            {SHIELD_PLATES.map((plate, idx) => (
              <group
                key={idx}
                ref={(el) => {
                  plateRefs.current[idx] = el;
                }}
              >
                <mesh>
                  <cylinderGeometry args={[0.31, 0.31, 0.045, 6]} />
                  <meshPhysicalMaterial
                    ref={(el) => {
                      plateMatRefs.current[idx] = el;
                    }}
                    color="#D82D8B"
                    emissive="#D82D8B"
                    emissiveIntensity={0.35}
                    roughness={0.18}
                    metalness={0.25}
                    transparent
                    opacity={0.34}
                  />
                  <Edges threshold={15} color={activeHexEdgeColor} />
                </mesh>
              </group>
            ))}
          </group>

          {/* Dual gyroscopic orbital rings */}
          <mesh ref={ringOneRef} rotation={[1.08, 0.25, 0]}>
            <torusGeometry args={[1.38, 0.018, 16, 96]} />
            <meshBasicMaterial
              ref={ringOneMatRef}
              color="#D82D8B"
              transparent
              opacity={0.72}
            />
          </mesh>

          <mesh ref={ringTwoRef} rotation={[0.45, 0.85, 0.5]}>
            <torusGeometry args={[1.56, 0.014, 16, 96]} />
            <meshBasicMaterial
              ref={ringTwoMatRef}
              color="#A50064"
              transparent
              opacity={0.55}
            />
          </mesh>
        </Float>

        {variant === "hero" && (
          <Sparkles
            count={28}
            scale={3.6}
            size={2.2}
            speed={boost || state === "scanning" ? 1.1 : 0.45}
            opacity={0.65}
            color={activeHexEdgeColor}
          />
        )}
      </group>

      {variant === "hero" && (
        <EffectComposer multisampling={0}>
          <Bloom
            mipmapBlur
            luminanceThreshold={0.42}
            intensity={boost ? 1.05 : 0.8}
          />
          <ChromaticAberration
            offset={
              new THREE.Vector2(
                state === "scanning" || state === "alert" ? 0.0014 : 0.0005,
                state === "scanning" || state === "alert" ? 0.0014 : 0.0005
              )
            }
            radialModulation={false}
            modulationOffset={0.15}
          />
        </EffectComposer>
      )}
    </>
  );
}

interface WebGLErrorBoundaryState {
  hasError: boolean;
}

class WebGLErrorBoundary extends React.Component<
  { fallback: React.ReactNode; children: React.ReactNode },
  WebGLErrorBoundaryState
> {
  state: WebGLErrorBoundaryState = { hasError: false };

  static getDerivedStateFromError(): WebGLErrorBoundaryState {
    return { hasError: true };
  }

  render() {
    if (this.state.hasError) {
      return this.props.fallback;
    }
    return this.props.children;
  }
}

function checkWebGLSupport(): boolean {
  if (typeof window === "undefined") return false;
  try {
    const canvas = document.createElement("canvas");
    return Boolean(
      window.WebGLRenderingContext &&
        (canvas.getContext("webgl2") ||
          canvas.getContext("webgl") ||
          canvas.getContext("experimental-webgl"))
    );
  } catch {
    return false;
  }
}

const emptySubscribe = () => () => {};

export function AgentShieldCanvas({
  state = "idle",
  boost = false,
  variant = "hero",
  className,
}: AgentShieldCanvasProps) {
  const webglReady = React.useSyncExternalStore(
    emptySubscribe,
    checkWebGLSupport,
    () => false
  );
  const pointerRef = React.useRef<{ x: number; y: number }>({ x: 0, y: 0 });

  React.useEffect(() => {
    const handlePointerMove = (e: PointerEvent) => {
      if (window.innerWidth <= 0 || window.innerHeight <= 0) return;
      pointerRef.current.x = (e.clientX / window.innerWidth) * 2 - 1;
      pointerRef.current.y = (e.clientY / window.innerHeight) * 2 - 1;
    };
    window.addEventListener("pointermove", handlePointerMove, { passive: true });
    return () => window.removeEventListener("pointermove", handlePointerMove);
  }, []);

  const fallback = (
    <ShieldOrbFallback
      state={state}
      boost={boost}
      variant={variant}
      className={className}
    />
  );

  if (!webglReady) {
    return fallback;
  }

  return (
    <WebGLErrorBoundary fallback={fallback}>
      <div
        className={cn(
          "relative flex items-center justify-center",
          variant === "compact" ? "size-11" : "h-52 w-52",
          className
        )}
        style={{
          maskImage:
            "radial-gradient(circle at center, rgba(0,0,0,1) 56%, rgba(0,0,0,0) 82%)",
          WebkitMaskImage:
            "radial-gradient(circle at center, rgba(0,0,0,1) 56%, rgba(0,0,0,0) 82%)",
        }}
      >
        <React.Suspense fallback={fallback}>
          <Canvas
            dpr={variant === "compact" ? [1, 1.5] : [1, 2]}
            camera={{
              position: [0, 0, variant === "compact" ? 4.3 : 4.6],
              fov: 40,
            }}
            gl={{
              alpha: true,
              antialias: true,
              premultipliedAlpha: false,
              powerPreference: "high-performance",
            }}
            onCreated={({ gl, scene }) => {
              scene.background = null;
              gl.setClearColor(0x000000, 0);
            }}
            style={{ background: "transparent" }}
            className="h-full w-full"
          >
            <AgentShieldSceneRig
              state={state}
              boost={boost}
              variant={variant}
              pointerRef={pointerRef}
            />
          </Canvas>
        </React.Suspense>
      </div>
    </WebGLErrorBoundary>
  );
}

export default AgentShieldCanvas;
