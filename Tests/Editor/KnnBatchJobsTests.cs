using System.Linq;
using KNN.Jobs;
using NUnit.Framework;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;

namespace KNN.Tests
{
    public class KnnBatchJobsTests
    {
        private const uint Seed = 12345;
        private const int DataSize = 10000;
        private const int QueryCount = 64;
        private const int IndicesPerJob = 8;
        private const float Range = 1000f;
        private const float Radius = 100f;
        // Large enough that even a box at a corner of the cloud is not empty
        private const float HalfBox = 100f;
        private const int K = 10;

        private NativeArray<float3> _points;
        private KnnContainer _knn;
        private bool _isBuilt;

        [SetUp]
        public void SetUp()
        {
            var random = new Random(Seed);
            _points = new NativeArray<float3>(DataSize, Allocator.Persistent);
            for (var i = 0; i < DataSize; i++)
            {
                _points[i] = random.NextFloat3() * Range;
            }

            _knn = new KnnContainer(_points, true, Allocator.Persistent);
            _isBuilt = true;
        }

        [TearDown]
        public void TearDown()
        {
            if (_isBuilt)
            {
                _knn.Dispose();
                _isBuilt = false;
            }

            if (_points.IsCreated)
            {
                _points.Dispose();
            }
        }

        [Test]
        public void BatchRadiusSorted_RandomPoints_LanesAscendingAndMatchUnsorted()
        {
            var random = new Random(Seed + 1);
            var input = new NativeArray<RadiusData>(QueryCount, Allocator.TempJob);
            try
            {
                for (var i = 0; i < QueryCount; i++)
                {
                    input[i] = new RadiusData { Position = random.NextFloat3() * Range, Radius = Radius };
                }

                var sorted = RunRadius(input, true);
                var unsorted = RunRadius(input, false);

                for (var i = 0; i < QueryCount; i++)
                {
                    AssertAscending(sorted[i], input[i].Position, $"query {i}");
                    CollectionAssert.AreEquivalent(unsorted[i], sorted[i], $"query {i}");
                }
            }
            finally
            {
                input.Dispose();
            }
        }

        [Test]
        public void BatchIntervalSorted_RandomPoints_LanesAscendingFromBoxCenter()
        {
            var random = new Random(Seed + 2);
            var input = new NativeArray<IntervalData>(QueryCount, Allocator.TempJob);
            try
            {
                for (var i = 0; i < QueryCount; i++)
                {
                    var center = random.NextFloat3() * Range;
                    input[i] = new IntervalData { Min = center - HalfBox, Max = center + HalfBox };
                }

                var sorted = RunInterval(input, true);
                var unsorted = RunInterval(input, false);

                for (var i = 0; i < QueryCount; i++)
                {
                    var center = (input[i].Min + input[i].Max) * 0.5f;
                    AssertAscending(sorted[i], center, $"query {i}");
                    CollectionAssert.AreEquivalent(unsorted[i], sorted[i], $"query {i}");
                }
            }
            finally
            {
                input.Dispose();
            }
        }

        [Test]
        public void BatchKNearest_RandomPoints_LanesAscendingAndMatchLinearSearch()
        {
            var random = new Random(Seed + 3);
            var input = new NativeArray<KNearestData>(QueryCount, Allocator.TempJob);
            try
            {
                for (var i = 0; i < QueryCount; i++)
                {
                    input[i] = new KNearestData { Position = random.NextFloat3() * Range, K = K };
                }

                var lanes = RunKNearest(input);

                for (var i = 0; i < QueryCount; i++)
                {
                    var query = input[i].Position;
                    AssertAscending(lanes[i], query, $"query {i}");

                    // Distances, not indices: equally distant points can come in any order
                    var expected = Enumerable.Range(0, _points.Length)
                        .Select(index => math.distancesq(_points[index], query)).OrderBy(d => d).Take(K).ToArray();
                    var actual = lanes[i].Select(index => math.distancesq(_points[index], query)).ToArray();
                    CollectionAssert.AreEqual(expected, actual, $"query {i}");
                }
            }
            finally
            {
                input.Dispose();
            }
        }

        private int[][] RunKNearest(NativeArray<KNearestData> input)
        {
            using var output = new NativeStream(input.Length, Allocator.TempJob);
            new KnnBatchKNearestJob { Container = _knn, Input = input, Output = output.AsWriter() }
                .ScheduleBatch(input.Length, IndicesPerJob).Complete();
            return ReadLanes(output, input.Length);
        }

        private int[][] RunRadius(NativeArray<RadiusData> input, bool sorted)
        {
            using var output = new NativeStream(input.Length, Allocator.TempJob);
            new KnnBatchRadiusJob { Container = _knn, Input = input, Output = output.AsWriter(), Sorted = sorted }
                .ScheduleBatch(input.Length, IndicesPerJob).Complete();
            return ReadLanes(output, input.Length);
        }

        private int[][] RunInterval(NativeArray<IntervalData> input, bool sorted)
        {
            using var output = new NativeStream(input.Length, Allocator.TempJob);
            new KnnBatchIntervalJob { Container = _knn, Input = input, Output = output.AsWriter(), Sorted = sorted }
                .ScheduleBatch(input.Length, IndicesPerJob).Complete();
            return ReadLanes(output, input.Length);
        }

        private static int[][] ReadLanes(NativeStream output, int laneCount)
        {
            var reader = output.AsReader();
            var lanes = new int[laneCount][];
            for (var lane = 0; lane < laneCount; lane++)
            {
                var count = reader.BeginForEachIndex(lane);
                lanes[lane] = new int[count];
                for (var i = 0; i < count; i++)
                {
                    lanes[lane][i] = reader.Read<int>();
                }

                reader.EndForEachIndex();
            }

            return lanes;
        }

        private void AssertAscending(int[] lane, float3 origin, string message)
        {
            Assert.That(lane.Length, Is.GreaterThan(0), $"{message}: empty lane tests nothing");

            var distances = lane.Select(index => math.distancesq(_points[index], origin)).ToArray();
            for (var i = 1; i < distances.Length; i++)
            {
                Assert.That(distances[i], Is.GreaterThanOrEqualTo(distances[i - 1]), $"{message}, hit {i}");
            }
        }
    }
}
