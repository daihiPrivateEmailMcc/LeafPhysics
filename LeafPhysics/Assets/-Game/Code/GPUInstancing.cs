using System;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;
using Random = UnityEngine.Random;

public class GPUInstancing : MonoBehaviour
{
    const int MaxDrawBatchSize = 1023;

    [SerializeField] private int instanceCount;
    [SerializeField] private float force;
    [SerializeField] private Vector3 gravity;
    [SerializeField][Range(0, 1)] private float upForce = 0.4f;
    [SerializeField][Range(0.1f, 1)] private float friction;
    [SerializeField] private float radius;
    [SerializeField] private float spawnHeight;
    [SerializeField] private float groundHeight;
    [SerializeField] private Vector2 positionRange;
    [SerializeField] private Vector2 scaleRange;
    [SerializeField] private Mesh mesh;
    [SerializeField] private Material material;
    [SerializeField] bool _castShadows = true;
    [SerializeField] private Transform head;
    NativeArray<Vector3> _velocities;
    NativeArray<Matrix4x4> _matrices;
    Matrix4x4[] _drawBatch;
    VelocityUtil _velocityUtil;
    MaterialPropertyBlock _materialProperties;

    void Start()
    {
        _materialProperties = new MaterialPropertyBlock();
        _velocityUtil = new VelocityUtil(head);

        int count = Mathf.Max(0, instanceCount);
        _velocities = new NativeArray<Vector3>(count, Allocator.Persistent);
        _matrices = new NativeArray<Matrix4x4>(count, Allocator.Persistent);
        _drawBatch = new Matrix4x4[Mathf.Min(count, MaxDrawBatchSize)];

        for (int index = 0; index < count; index++)
        {
            var position = new Vector3(Random.Range(-positionRange.x, positionRange.x), spawnHeight,
                Random.Range(-positionRange.y, positionRange.y));
            var rotation = Quaternion.Euler(0, Random.Range(-360, 360), 0);
            var scale = Vector3.one * Random.Range(scaleRange.x, scaleRange.y);
            _matrices[index] = Matrix4x4.TRS(position, rotation, scale);
        }
    }

    void Update()
    {
        if (_matrices.Length == 0) return;

        _velocityUtil.Update();
        UpdatePhysics();

        ShadowCastingMode shadowMode = _castShadows ? ShadowCastingMode.On : ShadowCastingMode.Off;
        int startIndex = 0;
        while (startIndex < _matrices.Length)
        {
            int batchCount = Mathf.Min(_matrices.Length - startIndex, MaxDrawBatchSize);
            NativeArray<Matrix4x4>.Copy(_matrices, startIndex, _drawBatch, 0, batchCount);
            Graphics.DrawMeshInstanced(mesh, 0, material, _drawBatch, batchCount, _materialProperties,
                shadowMode);
            startIndex += batchCount;
        }
    }

    void UpdatePhysics()
    {
        var job = new PhysicsJob
        {
            deltaTime = Time.deltaTime,
            force = force,
            friction = friction,
            groundHeight = groundHeight,
            headPosition = head.position,
            radius = radius,
            speed = _velocityUtil.speed,
            upForce = upForce,
            baseSeed = 1,
            velocities = _velocities,
            matrices = _matrices,
            gravity = gravity
        }.Schedule(_matrices.Length, 64);
        job.Complete();
    }

    void OnDestroy()
    {
        if (_matrices.IsCreated)
        {
            _matrices.Dispose();
        }

        if (_velocities.IsCreated)
        {
            _velocities.Dispose();
        }
    }

    #region PysicsJob
    [BurstCompile]
    public struct PhysicsJob : IJobParallelFor
    {
        [ReadOnly] public float force;
        [ReadOnly] public float upForce;
        [ReadOnly] public float radius;
        [ReadOnly] public float speed;
        [ReadOnly] public float deltaTime;
        [ReadOnly] public float groundHeight;
        [ReadOnly] public float friction;

        [ReadOnly] public Vector3 headPosition;
        [ReadOnly] public Vector3 gravity;

        [ReadOnly] public int baseSeed;
        [ReadOnly] public bool useSingleMatrix;

        public NativeArray<Matrix4x4> matrices;
        public NativeArray<Vector3> velocities;

        public void Execute(int index)
        {
            if (useSingleMatrix && index >= matrices.Length) return;

            matrices[index].Decompose(out Vector3 pos, out Quaternion rot, out Vector3 scale);
            Vector3 velocity = velocities[index];
            velocity += gravity * deltaTime;
            velocity -= velocity * deltaTime;
            var dist = Vector3.Distance(headPosition, pos);

            if (dist < radius)
            {
                var t = 1 - dist / radius;
                var dir = headPosition - pos;
                dir.y -= upForce;
                if (speed > 0.5f)
                {
                    velocity -= dir * (deltaTime * force * t * Mathf.Clamp01(speed));
                }
            }

            float nextHeight = pos.y + velocity.y * deltaTime;
            if (nextHeight <= groundHeight)
            {
                // 接地したフレームで全方向の移動を止める。
                nextHeight = groundHeight;
                velocity = Vector3.zero;
            }
            else if (velocity.sqrMagnitude > 1f)
            {
                // 配列を統合する前と同じ乱数シードを各インスタンスに割り当てる。
                var seed = baseSeed + index / MaxDrawBatchSize + index % MaxDrawBatchSize;
                var rnd = new Unity.Mathematics.Random((uint)seed);
                quaternion q = new quaternion(rnd.NextFloat(-1, 1), rnd.NextFloat(-1, 1), rnd.NextFloat(-1, 1), 0);
                q = quaternion.Euler(rnd.NextFloat3(-360, 360));
                rot = math.slerp(rot, q, 0.75f);
            }

            pos.x += velocity.x * deltaTime;
            pos.y = nextHeight;
            pos.z += velocity.z * deltaTime;
            velocities[index] = velocity;

            matrices[index] = float4x4.TRS(pos, rot, scale);
        }
    }
    #endregion
}
