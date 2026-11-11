import RealityKit
import SwiftUI
import TrenchTwinKit
import UIKit

/// The digital twin in 3D: the classified point cloud, the fitted pipes and the plane of the
/// cross-section being inspected. Orbit with one finger, zoom with two; tap a pipe to select it.
struct TrenchSceneView: View {
    let analysis: Analysis
    let points: PointBuffer?
    @Binding var selectedPipe: String?
    var station: Double
    var hiddenLabels: Set<PointLabel> = [.noise]

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var scene = TrenchScene()

    var body: some View {
        RealityView { content in
            content.camera = .virtual
            scene.build(analysis: analysis)
            content.add(scene.root)
            content.cameraTarget = scene.model
        } update: { _ in
            scene.select(selectedPipe)
            scene.moveStation(to: station, animated: !reduceMotion)
            scene.setHidden(hiddenLabels)
        }
        .realityViewCameraControls(.orbit)
        .gesture(
            SpatialTapGesture().targetedToAnyEntity().onEnded { value in
                let name = value.entity.name
                guard name.hasPrefix(TrenchScene.pipePrefix) else { return }
                let id = String(name.dropFirst(TrenchScene.pipePrefix.count))
                selectedPipe = selectedPipe == id ? nil : id
            }
        )
        .task(id: points?.count) {
            guard let points else { return }
            await scene.loadPoints(points, analysis: analysis)
            scene.setHidden(hiddenLabels)
        }
        .accessibilityElement()
        .accessibilityLabel("3D model of the trench")
        .accessibilityValue(Text(accessibilitySummary))
        .accessibilityHint("Drag to orbit, pinch to zoom.")
    }

    private var accessibilitySummary: String {
        let g = analysis.geometry
        return String(
            localized:
                "\(Fmt.metresSpoken(g.length)) long, \(Fmt.metresSpoken(g.depthMean)) deep, \(analysis.utilities.count) pipes")
    }
}

/// Owns the RealityKit entities so SwiftUI updates only touch what changed.
@MainActor
final class TrenchScene {
    static let pipePrefix = "pipe:"

    let root = Entity()
    /// Everything that belongs to the trench; the orbit camera targets it.
    let model = Entity()
    private var pipes: [String: ModelEntity] = [:]
    private var pointModels: [PointLabel: ModelEntity] = [:]
    private var stationPlane: ModelEntity?
    private var mapper = SceneMapper(center: .zero)
    private var analysis: Analysis?
    private var currentSelection: String??
    private var currentStation: Double?

    func build(analysis: Analysis) {
        guard self.analysis == nil else { return }
        self.analysis = analysis
        mapper = SceneMapper(analysis: analysis)
        root.addChild(model)

        let light = DirectionalLight()
        light.light.intensity = 4000
        light.look(at: .zero, from: [2, 6, 4], relativeTo: nil)
        root.addChild(light)

        for utility in analysis.utilities {
            let entity = makePipe(utility)
            pipes[utility.id] = entity
            model.addChild(entity)
        }

        let g = analysis.geometry
        let plane = ModelEntity(
            mesh: .generatePlane(width: Float(g.widthTop + 0.8), height: Float(g.depthMax + 0.5)),
            materials: [Self.planeMaterial])
        let u = mapper.sceneDirection(SIMD3(analysis.frame.u))
        plane.orientation = simd_quatf(from: [0, 0, 1], to: u)
        plane.name = "station"
        stationPlane = plane
        model.addChild(plane)
    }

    private func makePipe(_ utility: Utility) -> ModelEntity {
        let length = Float(max(utility.visibleLength, 0.2))
        let mesh = MeshResource.generateCylinder(height: length, radius: Float(utility.radius))
        let entity = ModelEntity(mesh: mesh, materials: [Self.pipeMaterial(selected: false, dimmed: false)])
        entity.name = Self.pipePrefix + utility.id
        entity.position = mapper.scene(SIMD3(utility.axisPointLocal))
        // Cylinders are built along +y; turn them onto the pipe axis.
        entity.orientation = simd_quatf(from: [0, 1, 0], to: mapper.sceneDirection(SIMD3(utility.direction)))
        entity.generateCollisionShapes(recursive: false)
        entity.components.set(InputTargetComponent())
        entity.components.set(HoverEffectComponent())
        return entity
    }

    func select(_ id: String?) {
        guard currentSelection != .some(id) else { return }
        currentSelection = .some(id)
        for (pipeID, entity) in pipes {
            entity.model?.materials = [
                Self.pipeMaterial(selected: pipeID == id, dimmed: id != nil && pipeID != id)
            ]
        }
    }

    /// Slides the section plane to `station` along the trench axis.
    func moveStation(to station: Double, animated: Bool) {
        guard let analysis, let plane = stationPlane, currentStation != station else { return }
        let first = currentStation == nil
        currentStation = station
        let local = SceneMapper.local(
            analysis: analysis, station: station, height: -analysis.geometry.depthMean / 2)
        var transform = plane.transform
        transform.translation = mapper.scene(local)
        if first || !animated {
            plane.transform = transform
        } else {
            plane.move(to: transform, relativeTo: plane.parent, duration: 0.35, timingFunction: .easeOut)
        }
    }

    func setHidden(_ hidden: Set<PointLabel>) {
        for (label, entity) in pointModels { entity.isEnabled = !hidden.contains(label) }
    }

    /// Builds one mesh per class off the main actor, then swaps them in.
    func loadPoints(_ buffer: PointBuffer, analysis: Analysis) async {
        let mapper = self.mapper
        let groups = await Task.detached(priority: .userInitiated) {
            PointMeshBuilder.meshes(buffer: buffer, mapper: mapper)
        }.value
        for group in groups {
            let label = group.label
            var descriptor = MeshDescriptor(name: "points-\(label.rawValue)")
            descriptor.positions = MeshBuffers.Positions(group.vertices)
            descriptor.primitives = .triangles(group.indices)
            guard let mesh = try? await MeshResource(from: [descriptor]) else { continue }
            let entity = ModelEntity(mesh: mesh, materials: [Self.pointMaterial(label)])
            entity.name = "points:\(label.rawValue)"
            pointModels[label]?.removeFromParent()
            pointModels[label] = entity
            model.addChild(entity)
        }
    }

    // MARK: Materials

    static func pipeMaterial(selected: Bool, dimmed: Bool) -> RealityKit.Material {
        var material = PhysicallyBasedMaterial()
        let orange = UIColor(PointLabel.utility.color)
        material.baseColor = .init(tint: dimmed ? orange.withAlphaComponent(0.35) : orange)
        material.roughness = 0.35
        if selected {
            material.emissiveColor = .init(color: orange)
            material.emissiveIntensity = 0.9
        }
        if dimmed { material.blending = .transparent(opacity: 0.35) }
        return material
    }

    static func pointMaterial(_ label: PointLabel) -> RealityKit.Material {
        UnlitMaterial(color: UIColor(label.color))
    }

    static var planeMaterial: RealityKit.Material {
        var material = UnlitMaterial(color: UIColor(Color.accentColor))
        material.blending = .transparent(opacity: 0.22)
        material.faceCulling = .none
        return material
    }
}

/// Turns points into tiny tetrahedra (visible from every side, no shader needed),
/// grouped by class so each class gets its colour and can be hidden.
nonisolated enum PointMeshBuilder {
    /// Edge of each point's tetrahedron in metres.
    static let size: Float = 0.014

    struct Group: Sendable {
        var label: PointLabel
        var vertices: [SIMD3<Float>]
        var indices: [UInt32]
    }

    static func meshes(buffer: PointBuffer, mapper: SceneMapper) -> [Group] {
        var groups: [UInt8: [SIMD3<Float>]] = [:]
        for i in 0..<buffer.count {
            groups[buffer.labels[i], default: []].append(mapper.scene(buffer.positions[i]))
        }
        let s = size
        let corners: [SIMD3<Float>] = [
            [0, s * 0.8165, 0], [-s / 2, -s * 0.2722, -s * 0.2887],
            [s / 2, -s * 0.2722, -s * 0.2887], [0, -s * 0.2722, s * 0.5774],
        ]
        let faces: [UInt32] = [0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2]
        var result: [Group] = []
        for (raw, positions) in groups.sorted(by: { $0.key < $1.key }) {
            guard let label = PointLabel(rawValue: raw), !positions.isEmpty else { continue }
            var vertices = [SIMD3<Float>]()
            vertices.reserveCapacity(positions.count * 4)
            var indices = [UInt32]()
            indices.reserveCapacity(positions.count * 12)
            for (n, p) in positions.enumerated() {
                let base = UInt32(n * 4)
                for c in corners { vertices.append(p + c) }
                for f in faces { indices.append(base + f) }
            }
            result.append(Group(label: label, vertices: vertices, indices: indices))
        }
        return result
    }
}
